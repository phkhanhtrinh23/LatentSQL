"""The initial instances of a gold query: edited copies of the original database."""
from __future__ import annotations

import os
import random
import shutil
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from pathlib import Path

from sqlglot import exp

from ..text2sql.execution import execute, same_rows, sorts_result
from ..text2sql.schema import Schema, connect, load_schema, quoted
from ..text2sql.syntax import parse_query
from .conditions import comparisons, join_keys, one_edit_variants
from .edits import change_multiplicities, insert_boundary_rows, insert_unmatched_row

Edit = Callable[[sqlite3.Connection], bool]
#: (child table, number of the foreign key); no number if SQLite cannot check the keys of the table
ViolatedKeys = set[tuple[str, "int | None"]]
#: a variant can lose a join condition and run very long, and one fast variant is enough
_VARIANT_SECONDS = 2.0


def build_instances(database: str, gold_sql: str, folder: Path, n: int = 5, seed: int = 0,
                    timeout: float = 30.0) -> list[str]:
    """Up to ``n`` instances, built from the gold query and the original database alone.

    An instance is kept only if it satisfies the keys that the original database satisfies, and if at
    least one query that differs from the gold query by one edit returns another result on it. A gold
    query without such variants, for example one that counts a table, skips the second condition.
    """
    rng = random.Random(seed)
    schema = load_schema(database)
    variants = one_edit_variants(gold_sql, rng)
    violated = violated_keys(database)
    folder.mkdir(parents=True, exist_ok=True)
    kept: list[str] = []
    for edit in _edits(gold_sql, schema, n, rng):
        if len(kept) == n:
            break
        path = str(folder / f"instance_{len(kept)}.sqlite")
        shutil.copyfile(database, path)
        if (_apply(edit, path, violated) and violated_keys(path) <= violated
                and _separates(gold_sql, variants, path, timeout)):
            kept.append(path)
        else:
            os.remove(path)
    return kept


def violated_keys(database: str) -> ViolatedKeys:
    """Every violated foreign key, except those to tables that the file does not contain."""
    violated = set()
    with closing(connect(database)) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        present = {name.lower() for name in tables}
        for table in tables:
            try:
                rows = conn.execute(f"PRAGMA foreign_key_check({quoted(table)})").fetchall()
            except sqlite3.OperationalError:
                violated.add((table, None))
                continue
            violated |= {(table, number) for _, _, parent, number in rows if parent.lower() in present}
    return violated


def _edits(gold_sql: str, schema: Schema, n: int, rng: random.Random) -> Iterator[Edit]:
    """Boundary rows for each comparison and join in random order, then changed multiplicities."""
    compared, joined = comparisons(gold_sql, schema), join_keys(gold_sql, schema)
    for target in rng.sample(compared, len(compared)):
        yield lambda conn, target=target: insert_boundary_rows(conn, schema, target, compared, rng)
    for key in rng.sample(joined, len(joined)):
        yield lambda conn, key=key: insert_unmatched_row(conn, schema, key, compared, rng)
    named = (schema.table(t.name) for t in parse_query(gold_sql).find_all(exp.Table))
    tables = list(dict.fromkeys(table.name for table in named if table is not None))
    for _ in range(2 * n):
        yield lambda conn: change_multiplicities(conn, schema, tables, rng)


def _apply(edit: Edit, path: str, violated: ViolatedKeys) -> bool:
    # a key that is declared on a missing or non-unique column would block every write to its table
    enforce = all(number is not None for _, number in violated)
    with closing(sqlite3.connect(path)) as conn:
        conn.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
        conn.execute(f"PRAGMA foreign_keys = {'ON' if enforce else 'OFF'}")
        changed = edit(conn)
        conn.commit()
    return changed


def _separates(gold_sql: str, variants: Sequence[str], path: str, timeout: float) -> bool:
    gold = execute(path, gold_sql, timeout)
    if not gold.ok or not variants:
        return gold.ok
    ordered = sorts_result(gold_sql)
    results = (execute(path, variant, min(timeout, _VARIANT_SECONDS)) for variant in variants)
    return any(result.ok and not same_rows(result, gold, ordered) for result in results)
