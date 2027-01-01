"""Matched supervised ablations. Run from repository root with PYTHONPATH=."""

import json
import os
import random
import time
import gc
from pathlib import Path
import torch
from latentsql import Example, LatentSQL, PlanConfig, compile_plan, train_supervised
from latentsql.config import SupervisedConfig
from latentsql.training.supervised import Record
from latentsql.text2sql.prompt import build_prompt
from latentsql.text2sql.execution import execute, execution_match

def split_size(name):
    value = os.getenv(name, "")
    if not value.isdecimal() or int(value) <= 0 or int(value) % 4:
        raise SystemExit(f"Set {name} to a positive multiple of four.")
    return int(value)


train_size = split_size("TRAIN_SIZE")
eval_size = split_size("EVAL_SIZE")
root = Path(os.environ["SPIDER"])
flow_path = Path(os.environ["FLOW"])
if not root.is_dir() or not flow_path.is_file():
    raise SystemExit("Set SPIDER to the Spider SFT directory and FLOW to the SQLFlow Spider JSON file.")
model_name = os.getenv("MODEL", "Qwen/Qwen2.5-Coder-0.5B-Instruct")
folder = Path(os.getenv("OUTPUT", "reports/pilot"))
folder.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
torch.manual_seed(0)
base = LatentSQL.from_pretrained(model_name)
rng = random.Random(42)
flow = json.loads(flow_path.read_text())
rng.shuffle(flow)


spider_train = json.load(open(root / "sft_spider_train_text2sql.json"))
heldout = set(random.Random(11).sample(sorted({x["db_id"] for x in spider_train}), 40))


def sample(split, n):
    spider = json.load(open(root / f"sft_spider_{split}_text2sql.json"))
    dbs = {r["db_id"] for r in spider}
    dbs = dbs - heldout if split == "train" else dbs | heldout
    rng.shuffle(spider)
    rows = []
    seen = set()
    for group in range(4):
        for r in spider if group == 0 else flow:
            db = r["db_id"]
            sql = r.get("SQL", r.get("sql"))
            if db not in dbs or (db, sql) in seen or len(sql) > 580:
                continue
            if group == 0 and sql.lower().count("select") < 2:
                continue
            path = str(root / "database" / db / (db + ".sqlite"))
            if not Path(path).exists():
                continue
            ex = Example(r["question"], path, sql, match_rule="spider")
            prompt = build_prompt(ex)
            plan = compile_plan(sql, prompt.schema, 32, scopes=True, relations=True)
            derived = any("DEFINE_REL_0" in t.operators for t in plan)
            if not plan or (group == 1 and len(plan) <= 8) or (group >= 2 and not derived):
                continue
            ids = base.backbone.query_ids(sql)
            length = len(base.encode(prompt)[0]) + len(ids) + 34
            if length > 1050 or len(ids) > 140 or not execute(path, sql, 1).ok:
                continue
            rows.append((ex, prompt, ids, length))
            seen.add((db, sql))
            if len(rows) == (group + 1) * n:
                break
        assert len(rows) == (group + 1) * n, (split, group, len(rows))
    return rows


train = sample("train", train_size // 4)
test = sample("dev", eval_size // 4)
assert not {r[0].database for r in train} & {r[0].database for r in test}
manifest = {}
for split, samples in [("train", train), ("test", test)]:
    manifest[split] = [
        dict(
            db=Path(ex.database).stem,
            question=ex.question,
            gold=ex.gold_sql,
            source="Spider" if i < len(samples) // 4 else "SQLFlow",
            uncapped=len(compile_plan(ex.gold_sql, prompt.schema, 10000, scopes=False, relations=False)),
            derived=any(
                "DEFINE_REL_0" in t.operators
                for t in compile_plan(ex.gold_sql, prompt.schema, scopes=False, relations=True)
            ),
        )
        for i, (ex, prompt, _, _) in enumerate(samples)
    ]
manifest_path = folder / "split.json"
if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
    raise ValueError("Sample changed. Use a new OUTPUT directory.")
manifest_path.write_text(json.dumps(manifest, indent=2))
if os.getenv("SPLIT_ONLY"):
    raise SystemExit
print("sample ready", flush=True)
initial = [p.detach().clone() for p in base.adapter_parameters()]
for k in [8, 16, 4, 32]:
    for s, r in [(False, False), (True, False), (False, True), (True, True)]:
        name = f"k{k}_s{int(s)}_r{int(r)}"
        dest = folder / (name + ".json")
        if dest.exists():
            continue
        start = time.monotonic()
        for p, v in zip(base.adapter_parameters(), initial):
            p.data.copy_(v)
        model = LatentSQL(base.model, base.backbone.tokenizer, PlanConfig(max_steps=k, scopes=s, relations=r))

        def gold(row):
            return compile_plan(row[0].gold_sql, row[1].schema, k, scopes=s, relations=r)

        records = [Record(x[0], x[1], gold(x), x[2], x[3]) for x in train]
        losses = train_supervised(
            model,
            records,
            SupervisedConfig(
                epochs=2, batch_size=8, learning_rate=2e-4, late_learning_rate=1e-4, max_tokens_per_pass=4600
            ),
        )
        print(name, losses, time.monotonic() - start, flush=True)
        output = []
        with torch.no_grad():
            for j in range(0, len(test), 16):
                batch = test[j : j + 16]
                gens = model.generate(model.read([x[1] for x in batch]), max_query_tokens=144)
                for x, g in zip(batch, gens):
                    ex = x[0]

                    def labels(plan):
                        return {(i, c) for i, t in enumerate(plan) for c in (*t.operators, *t.items)}

                    a, b = labels(g.plan), labels(gold(x))
                    ok = execute(ex.database, g.sql, 2).ok
                    match = ok and execution_match(g.sql, ex.gold_sql, ex.database, "spider", 2)
                    output.append(
                        dict(
                            question=ex.question,
                            db=Path(ex.database).stem,
                            sql=g.sql,
                            valid=ok,
                            match=match,
                            f1=2 * len(a & b) / (len(a) + len(b)),
                            exact=a == b,
                            steps=len(g.plan),
                        )
                    )
        seconds = time.monotonic() - start
        print(name, sum(x["match"] for x in output), seconds, flush=True)
        dest.write_text(json.dumps(dict(losses=losses, seconds=seconds, results=output), indent=2))
        del model
        gc.collect()
