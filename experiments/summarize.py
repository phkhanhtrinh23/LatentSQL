"""Summarize paired execution results and compiler coverage."""

import csv
import os
import json
import statistics
from pathlib import Path

folder = Path(os.getenv("OUTPUT", "reports/pilot"))
test = json.loads((folder / "split.json").read_text())["test"]


def read(name):
    results = json.loads((folder / (name + ".json")).read_text())["results"]
    assert [(x["question"], x["db"]) for x in results] == [(x["question"], x["db"]) for x in test]
    return results


baseline = read("k8_s0_r0")
rows = []
for k in [8, 16, 4, 32]:
    for s, r in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        name = f"k{k}_s{s}_r{r}"
        results = read(name)
        wins = sum(y["match"] and not x["match"] for x, y in zip(baseline, results))
        losses = sum(x["match"] and not y["match"] for x, y in zip(baseline, results))
        rows.append(
            dict(
                run=name,
                matched=sum(x["match"] for x in results),
                valid=sum(x["valid"] for x in results),
                wins=wins,
                losses=losses,
                long=sum(x["match"] for x, t in zip(results, test) if t["uncapped"] > 8),
                derived=sum(x["match"] for x, t in zip(results, test) if t["derived"]),
                plan_f1=round(statistics.mean(x["f1"] for x in results), 4),
                exact=sum(x["exact"] for x in results),
                mean_steps=round(statistics.mean(x["steps"] for x in results), 2),
                at_cap=sum(x["steps"] == k for x in results),
            )
        )
with open(os.getenv("SUMMARY", "reports/ablation.csv"), "w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print("|", " | ".join(map(str, row.values())), "|")
