"""Read the question files of BIRD and Spider from a local folder."""
from __future__ import annotations

import json
from pathlib import Path

from .example import Example


def load_bird(questions: str | Path, databases: str | Path) -> list[Example]:
    """Questions of a BIRD file (``train.json`` or ``dev.json``)."""
    return [
        Example(question=row["question"], database=_database(databases, row["db_id"]),
                gold_sql=row["SQL"], knowledge=row.get("evidence") or "", match_rule="bird")
        for row in _read(questions)
    ]


def load_spider(questions: str | Path, databases: str | Path) -> list[Example]:
    """Questions of a Spider file (``train_spider.json``, ``train_others.json`` or ``dev.json``)."""
    return [
        Example(question=row["question"], database=_database(databases, row["db_id"]),
                gold_sql=row["query"], match_rule="spider")
        for row in _read(questions)
    ]


def _read(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _database(root: str | Path, db_id: str) -> str:
    return str(Path(root) / db_id / f"{db_id}.sqlite")
