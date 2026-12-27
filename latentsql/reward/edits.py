"""Edits that turn a copy of a database into an instance.

Every function edits an open connection and returns whether anything changed. SQLite enforces the
keys, so an edit that would break one has no effect.
"""
from __future__ import annotations

import random
import sqlite3
from collections.abc import Sequence
from typing import Any

from ..text2sql.schema import Column, Schema, Table, quoted
from .conditions import Comparison, JoinKey

#: shares of the rows of a table that are removed, duplicated and changed, and the most rows per kind
REMOVED, DUPLICATED, CHANGED, MAX_ROWS = 0.15, 0.10, 0.05, 50


def insert_boundary_rows(conn: sqlite3.Connection, schema: Schema, target: Comparison,
                         comparisons: Sequence[Comparison], rng: random.Random) -> bool:
    """A row that satisfies ``target`` and one that narrowly fails it. Both satisfy the comparisons on
    the other columns of the table where possible, so that only ``target`` decides."""
    table = schema.table(target.table)
    fixed = _satisfying_values(table, comparisons)
    inserted = False
    for value in _boundary(target):
        if value is not None:
            row = _new_row(conn, table, {**fixed, target.column.lower(): value}, rng)
            inserted |= _insert(conn, table, row)
    return inserted


def insert_unmatched_row(conn: sqlite3.Connection, schema: Schema, key: JoinKey,
                         comparisons: Sequence[Comparison], rng: random.Random) -> bool:
    """A row of the first table of a join without a partner in the second. Where the first table is the
    child of a foreign key, the row has NULL as its key."""
    table = schema.table(key.table)
    fixed = _satisfying_values(table, comparisons)
    unused = _after_largest([_largest(conn, key.table, key.column),
                             _largest(conn, key.joined_table, key.joined_column)])
    return any(_insert(conn, table, _new_row(conn, table, {**fixed, key.column.lower(): value}, rng))
               for value in (unused, None))


def change_multiplicities(conn: sqlite3.Connection, schema: Schema, tables: Sequence[str],
                          rng: random.Random) -> bool:
    """Remove, duplicate and change a few rows of the given tables. A duplicate gets a new key, and other
    keys are never changed."""
    changed = False
    for table in map(schema.table, tables):
        try:
            rows = [r[0] for r in conn.execute(f"SELECT rowid FROM {quoted(table.name)}")]
        except sqlite3.OperationalError:             # a table WITHOUT ROWID
            continue
        rng.shuffle(rows)
        n_removed, n_duplicated, n_changed = (
            min(MAX_ROWS, int(len(rows) * share)) for share in (REMOVED, DUPLICATED, CHANGED))
        removed, kept = rows[:n_removed], rows[n_removed:]
        for rowid in removed:
            changed |= _run(conn, f"DELETE FROM {quoted(table.name)} WHERE rowid = ?", (rowid,))
        for rowid in kept[:n_duplicated]:
            changed |= _duplicate(conn, table, rowid)
        numeric = [c for c in table.columns if c.is_numeric and not _is_key(schema, table, c)]
        for rowid in rng.sample(kept, max(n_changed, min(1, len(kept)))) if numeric else ():
            changed |= _shift(conn, table, rng.choice(numeric), rowid, rng.choice((-1, 1)))
    return changed


def _boundary(comparison: Comparison) -> tuple[Any, Any]:
    """A value that satisfies the comparison and one that narrowly fails it."""
    constant = comparison.constant
    above, below = _next(constant, 1), _next(constant, -1)
    return {"=": (constant, above), "!=": (above, constant),
            ">": (above, constant), ">=": (constant, below),
            "<": (below, constant), "<=": (constant, above)}[comparison.operator]


def _next(value: Any, direction: int) -> Any:
    """A value just above or below: one step for integers, a relative step of 1e-6 for other numbers, and
    a neighbour in the sort order for text (None if there is none)."""
    if isinstance(value, int):
        return value + direction
    if isinstance(value, float):
        return value + direction * max(abs(value) * 1e-6, 1e-6)
    if direction > 0:
        return value + "0"
    return value[:-1] + chr(ord(value[-1]) - 1) if value and ord(value[-1]) > 32 else None


def _satisfying_values(table: Table, comparisons: Sequence[Comparison]) -> dict[str, Any]:
    """For each compared column of the table, by lower-case name: a value at the boundary of one of its
    comparisons that satisfies all of them, if there is one."""
    values = {}
    own = [c for c in comparisons if c.table == table.name]
    for column in dict.fromkeys(c.column.lower() for c in own):
        same = [c for c in own if c.column.lower() == column]
        candidates = [value for c in same for value in _boundary(c) if value is not None]
        value = next((v for v in candidates if all(c.holds(v) for c in same)), None)
        if value is not None:
            values[column] = value
    return values


def _new_row(conn: sqlite3.Connection, table: Table, fixed: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """A row with the fixed values, a new key, and values of existing rows elsewhere."""
    key = _single_key(table)
    row = {}
    for column in table.columns:
        if column.name.lower() in fixed:
            row[column.name] = fixed[column.name.lower()]
        elif column is key:
            row[column.name] = _after_largest([_largest(conn, table.name, column.name)])
        else:
            values = [r[0] for r in conn.execute(
                f"SELECT DISTINCT {quoted(column.name)} FROM {quoted(table.name)} "
                f"WHERE {quoted(column.name)} IS NOT NULL LIMIT 20")]
            row[column.name] = rng.choice(values) if values else _default(column)
    return row


def _default(column: Column) -> Any:
    if not column.not_null:
        return None
    return 0 if column.is_numeric else "none"


def _single_key(table: Table) -> Column | None:
    keys = [c for c in table.columns if c.primary_key]
    return keys[0] if len(keys) == 1 else None


def _is_key(schema: Schema, table: Table, column: Column) -> bool:
    ends = {(k.table.lower(), k.column.lower()) for k in schema.foreign_keys}
    ends |= {(k.parent_table.lower(), k.parent_column.lower()) for k in schema.foreign_keys}
    return column.primary_key or (table.name.lower(), column.name.lower()) in ends


def _largest(conn: sqlite3.Connection, table: str, column: str) -> Any:
    return conn.execute(f"SELECT MAX({quoted(column)}) FROM {quoted(table)}").fetchone()[0]


def _after_largest(values: Sequence[Any]) -> Any:
    """A value that is larger than all given ones in SQLite's order, where text follows numbers."""
    texts = [str(v) for v in values if isinstance(v, (str, bytes))]
    if texts:
        return max(texts) + "0"
    return max((int(v) for v in values if v is not None), default=0) + 1


def _duplicate(conn: sqlite3.Connection, table: Table, rowid: int) -> bool:
    values = conn.execute(f"SELECT {', '.join(quoted(c.name) for c in table.columns)} "
                          f"FROM {quoted(table.name)} WHERE rowid = ?", (rowid,)).fetchone()
    if values is None:                               # removed together with its parent
        return False
    row = dict(zip((c.name for c in table.columns), values))
    key = _single_key(table)
    if key is not None:
        row[key.name] = _after_largest([_largest(conn, table.name, key.name)])
    return _insert(conn, table, row)


def _shift(conn: sqlite3.Connection, table: Table, column: Column, rowid: int, direction: int) -> bool:
    old = conn.execute(f"SELECT {quoted(column.name)} FROM {quoted(table.name)} WHERE rowid = ?", (rowid,)).fetchone()
    if old is None or not isinstance(old[0], (int, float)):
        return False
    return _run(conn, f"UPDATE {quoted(table.name)} SET {quoted(column.name)} = ? WHERE rowid = ?",
                (_next(old[0], direction), rowid))


def _insert(conn: sqlite3.Connection, table: Table, row: dict[str, Any]) -> bool:
    columns, marks = ", ".join(map(quoted, row)), ", ".join("?" * len(row))
    return _run(conn, f"INSERT INTO {quoted(table.name)} ({columns}) VALUES ({marks})", tuple(row.values()))


def _run(conn: sqlite3.Connection, sql: str, parameters: tuple) -> bool:
    try:
        return conn.execute(sql, parameters).rowcount > 0
    except (sqlite3.Error, OverflowError):           # a constraint of the table, or an integer over 64 bits
        return False
