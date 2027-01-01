# LatentSQL

Code for the method of the paper *LatentSQL*: latent query plans for Text2SQL with small language models.

Before it writes a query, the model reasons in a few latent steps instead of written text. Each step selects
SQL operators, base tables and columns, query scope codes, and derived schema codes.
Plans are compiled from gold queries, so no teacher model is needed. Since every plan has a probability,
reinforcement learning with an execution reward trains the plans together with the queries.

![LatentSQL pipeline from a question and database schema through latent planning to SQL generation](figures/pipeline_v6.png)

## Install

LatentSQL needs Python 3.10 or later, and a GPU to train models of useful size.

```bash
uv sync                # or: pip install -e .
uv run pytest          # runs on a CPU in under a minute and downloads nothing
```

The counterexample search of the reward uses [VeriEQL](https://github.com/VeriEQL/VeriEQL). It needs
old versions of its dependencies, and its own changed files of the z3 package, so it gets an environment of its own:

```bash
git clone https://github.com/VeriEQL/VeriEQL ../VeriEQL
uv venv ../verieql-env --python 3.10
uv pip install -p ../verieql-env -r ../VeriEQL/requirements.txt "z3-solver==4.12.6.0" "setuptools<81"
cp ../VeriEQL/z3py_libs/*.py ../verieql-env/lib/python3.10/site-packages/z3/
```

## Data

The repository contains no data. Download [BIRD](https://bird-bench.github.io/) and
[Spider](https://yale-lily.github.io/spider) from their websites. Replace the placeholders below with your own file and directory names.
The loaders need the question file and the folder with one SQLite database per `db_id`.

## Use

Supervised training on gold plans and gold queries:

```python
from latentsql import LatentSQL, build_records, load_bird, load_spider, train_supervised

examples = load_bird("<path_to_bird_train_json>", "<path_to_bird_databases>")
examples += load_spider("<path_to_spider_train_json>", "<path_to_spider_databases>")
examples += load_spider("<path_to_spider_train_others_json>", "<path_to_spider_databases>")

model = LatentSQL.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct")
records = build_records(model, examples)
train_supervised(model, records)
model.save("outputs/supervised")
```

Reinforcement learning on sampled plans and queries. Without a verifier, the reward uses only the edited
copies of each database:

```python
from latentsql import ExecutionReward, VeriEQL, train_rl

verifier = VeriEQL("../verieql-env/bin/python", "../VeriEQL")
train_rl(model, records, ExecutionReward("outputs/instances", verifier))
verifier.close()
model.save("outputs/rl")
```

Prediction with one query, or by a vote over 30 samples:

```python
from latentsql import Example, LatentSQL, predict, predict_by_vote

model = LatentSQL.load("outputs/rl")
example = Example("Which city has the most museums?", "<path_to_sqlite_database>")
answer = predict(model, example)
print(answer.sql)
for step in answer.plan:
    print(step.operators, step.items)

print(predict_by_vote(model, example).sql)
```

All settings are in `latentsql/config.py`. The defaults are those of the paper, and values that the paper
does not list (for example the learning rate of the codes in RL) are the ones of our implementation.

## Layout

| Path | Content |
|---|---|
| `latentsql/text2sql/` | questions, schemas, retrieved values, prompts, query execution |
| `latentsql/plan/` | the operators, and the compiler from a gold query to its plan |
| `latentsql/model/` | codes, latent steps and their probabilities, generation |
| `latentsql/reward/` | atomic operations, edited databases, counterexamples, the reward |
| `latentsql/training/` | supervised training and reinforcement learning |
| `latentsql/inference.py` | prediction with one query or by a vote |
| `tests/` | offline unit tests |

## Scope

LatentSQL supports SQLite and Transformers models with a fast tokenizer and a chat template.
The pilot scripts cover planning ablations. Full benchmark training runs and model weights are outside this release.

## License

MIT, see [LICENSE](LICENSE).

## Planning ablations

The default plan uses up to eight steps. Both query scope codes (`scopes`) and derived schema
codes (`relations`) are enabled. Disable either family for an ablation.

```python
from latentsql import PlanConfig, LatentSQL, compile_plan

config = PlanConfig(scopes=False)  # omit query scope codes
model = LatentSQL.from_pretrained("Qwen/Qwen2.5-Coder-0.5B-Instruct", config)
plan = compile_plan(sql, schema, config.max_steps, scopes=config.scopes, relations=config.relations)
```

Supervised training uses the model's settings. Inference restores the saved settings.

The pilot requires Spider SFT files, the corresponding SQLite databases and the SQLFlow Spider JSON.
Replace the placeholders with your dataset paths and the total number of examples for each split.
Each total must be a positive multiple of four because the sampler draws four equal groups.
Use a new output directory for a fresh run.

```bash
export SPIDER="<path_to_spider_sft_directory>"
export FLOW="<path_to_sqlflow_spider_json>"
export TRAIN_SIZE="<number_of_training_examples>"
export EVAL_SIZE="<number_of_evaluation_examples>"
export OUTPUT="outputs/pilot"
PYTHONPATH=. python experiments/pilot.py
SUMMARY="$OUTPUT/summary.csv" python experiments/summarize.py
```

The compiler sweep also requires PyArrow. Keep SPIDER set as above.
Run from the directory containing the SQLFlow, MiniDev and ScienceBenchmark files.

```bash
export BIRD="<path_to_bird_directory>"
export SPIDER_TABLES="<path_to_spider_tables_json>"
export SPIDER2="<path_to_spider2_lite_directory>"
export BEAVER="<path_to_beaver_directory>"
repo="$PWD"
mkdir -p "$repo/reports"
cd "<path_to_benchmark_files>"
PYTHONPATH="$repo" COVERAGE="$repo/reports/coverage.csv" python "$repo/experiments/coverage.py"
```
