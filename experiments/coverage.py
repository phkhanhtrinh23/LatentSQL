"""Run from the benchmark directory with dataset locations supplied via environment variables."""

import json
import glob
import logging
import multiprocessing
import csv
import itertools
import os
from pathlib import Path
import pyarrow.parquet as pq
from latentsql import compile_plan
from latentsql.text2sql.schema import Table, Column, Schema, load_schema
from latentsql.plan.compiler import cap_plan
from latentsql.plan.bindings import vocabulary

logging.disable(logging.WARNING)
bird = Path(os.environ["BIRD"])
sp = Path(os.environ["SPIDER"])
s2 = Path(os.environ["SPIDER2"])
bv = Path(os.environ["BEAVER"])


def read(f):
    return json.loads(Path(f).read_text())


def lines(f):
    return list(map(json.loads, open(f)))


def schema(d):
    return Schema("", tuple(Table(t, tuple(Column(c, "") for c in cols)) for t, cols in d.items()))


schemas = {}
for f in (bv / "beaver-table/data").glob("*.parquet"):
    a = pq.read_table(f).to_pylist()
    schemas[a[0]["db"]] = schema({i["table_name"]: json.loads(i["column_names"]) for i in a})
for f in (
    glob.glob("*_tables.json")
    + [bird / x / (x + "_tables.json") for x in ["train", "dev"]]
    + [Path(os.environ["SPIDER_TABLES"])]
):
    for a in read(f):
        schemas[a["db_id"]] = schema(
            {
                t: [c for j, c in a["column_names_original"] if j == k]
                for k, t in enumerate(a["table_names_original"])
            }
        )


def datasets():
    for x in ["dev", "train"]:
        yield "Spider_" + x, read(sp / f"sft_spider_{x}_text2sql.json")
        yield "BIRD_" + x, read(bird / x / (x + ".json"))
    yield "MiniDev", lines("bird_mini_dev_mini_dev_sqlite.jsonl")
    for f in sorted(glob.glob("SQLFlow_sqlflow*")):
        yield Path(f).stem, read(f)
    for x in ["dev", "seed", "synth"]:
        for db in ["cordis", "oncomx", "sdss"]:
            yield db + "_" + x, read(db + "_" + x + ".json")
    for f in sorted((bv / "beaver-query/data").glob("*parquet")):
        yield "BEAVER_" + f.stem.split("-")[0], pq.read_table(f).to_pylist()
    a = lines(s2 / "spider2-lite.jsonl")
    for i in a:
        f = s2 / "evaluation_suite/gold/sql" / (i["instance_id"] + ".sql")
        i["SQL"] = f.read_text() if f.exists() else ""
    print("Spider2", len(a), sum(bool(i["SQL"]) for i in a), flush=True)
    yield "Spider2_local", [i for i in a if i["instance_id"].startswith("local")]


def process(pair):
    db, sql = pair
    s = schemas.get(db, Schema("", ()))
    f = s2 / "resource/databases/spider2-localdb" / (db + ".sqlite")
    if db not in schemas and f.exists():
        s = load_schema(str(f))
    result = []
    for scopes, relations in itertools.product([False, True], repeat=2):
        full = compile_plan(sql, s, 100000, scopes=scopes, relations=relations)
        vocab = set(vocabulary(scopes, relations))
        for k in (4, 8, 16, 32):
            p = cap_plan(full, k)
            ops = {o for t in p for o in t.operators}
            assert ops <= vocab
            result.append(
                (
                    int(bool(p)),
                    int(len(full) > k),
                    len(p),
                    int(any(o.startswith("REF_Q") for o in ops)),
                    int(any(o.startswith("REL_") for o in ops)),
                    int(any(o.startswith("COL_") for o in ops)),
                    int(any(o.endswith("OTHER") for o in ops)),
                )
            )
    return result


if __name__ == "__main__":
    with multiprocessing.Pool(10) as pool, open(os.environ["COVERAGE"], "w") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "dataset",
                "scopes",
                "relations",
                "k",
                "rows",
                "plans",
                "merged",
                "total_steps",
                "scope_refs",
                "relation_refs",
                "column_refs",
                "overflow",
            ]
        )
        for name, a in datasets():
            rows = [(i.get("db_id", i.get("db")), i.get("SQL", i.get("query", i.get("sql")))) for i in a]
            rows = [p for p in rows if p[1]]
            counts = pool.map(process, rows, 32)
            for params, r in zip(itertools.product([0, 1], [0, 1], [4, 8, 16, 32]), zip(*counts)):
                w.writerow([name, *params, len(rows), *map(sum, zip(*r))])
            out.flush()
            print(name, len(rows), flush=True)
