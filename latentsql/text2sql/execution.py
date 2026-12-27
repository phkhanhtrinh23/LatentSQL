"""Query execution and execution accuracy (EX)."""
from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass

from .schema import connect

#: a query with more rows counts as failed
MAX_ROWS = 1_000_000

_READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
_STRING_OR_DISTINCT = re.compile(r"""('(?:[^']|'')*'|"[^"]*"|`[^`]*`)|\bdistinct\b""", re.IGNORECASE)
_STRING_OR_COMMENT = re.compile(r"""'(?:[^']|'')*'|"[^"]*"|`[^`]*`|--[^\n]*|/\*.*?\*/""", re.DOTALL)
#: column orders tried before two results count as different
_MAX_COLUMN_ORDERS = 5000


@dataclass(frozen=True)
class Result:
    rows: tuple[tuple, ...] = ()
    error: str = ""
    n_columns: int = 0

    @property
    def ok(self) -> bool:
        return not self.error


def execute(database: str, sql: str, timeout: float = 30.0) -> Result:
    """Run a ``SELECT`` on a database file. Any other statement, an SQL error or a timeout gives a
    result with ``error`` set."""
    with closing(connect(database)) as conn:
        return execute_on(conn, sql, timeout)


def execute_on(conn: sqlite3.Connection, sql: str, timeout: float = 30.0) -> Result:
    """As :func:`execute`, on an open connection."""
    if not sql.strip():
        return Result(error="empty query")
    deadline = time.monotonic() + timeout
    conn.set_progress_handler(lambda: time.monotonic() > deadline, 2000)
    conn.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in _READ_ACTIONS else sqlite3.SQLITE_DENY)
    try:
        cursor = conn.execute(sql)
        rows = tuple(cursor.fetchmany(MAX_ROWS + 1))
        if len(rows) > MAX_ROWS:
            return Result(error=f"more than {MAX_ROWS} rows")
        return Result(rows, n_columns=len(cursor.description or ()))
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as exc:
        return Result(error=f"{type(exc).__name__}: {exc}")
    finally:
        conn.set_progress_handler(None, 0)
        conn.set_authorizer(None)


def execution_match(predicted: str, gold: str, database: str, rule: str = "strict", timeout: float = 30.0) -> bool:
    """EX(Y, Y*, D) by the official rule of a benchmark.

    ``bird``: equal sets of rows. ``spider``: equal multisets of rows up to one permutation of the
    columns, in the same order if the gold query sorts; DISTINCT is ignored. ``strict``: see
    :func:`same_rows`.
    """
    if rule == "spider":
        predicted, gold = _spider_form(predicted), _spider_form(gold)
    elif rule not in ("bird", "strict"):
        raise ValueError(f"unknown match rule {rule!r}: use 'bird', 'spider' or 'strict'")
    expected = execute(database, gold, timeout)
    result = execute(database, predicted, timeout)
    if not (expected.ok and result.ok):
        return False
    if rule == "bird":
        return set(result.rows) == set(expected.rows)
    if rule == "spider":
        return _same_up_to_columns(result.rows, expected.rows, "order by" in gold.lower())
    return same_rows(result, expected, sorts_result(gold))


def same_rows(result: Result, expected: Result, ordered: bool) -> bool:
    """The same columns and rows with the same multiplicity, and in the same order if ``ordered``."""
    if not (result.ok and expected.ok) or result.n_columns != expected.n_columns:
        return False
    if ordered:
        return result.rows == expected.rows
    return Counter(result.rows) == Counter(expected.rows)


def sorts_result(sql: str) -> bool:
    """Whether the outermost query has an ORDER BY."""
    depth = 0
    for match in re.finditer(r"[()]|\border\s+by\b", _STRING_OR_COMMENT.sub(" ", sql), re.IGNORECASE):
        token = match.group()
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth == 0:
            return True
    return False


def _spider_form(sql: str) -> str:
    """The query as the evaluation script of Spider runs it."""
    for spaced, operator in (("> =", ">="), ("< =", "<="), ("! =", "!=")):
        sql = sql.replace(spaced, operator)
    return _STRING_OR_DISTINCT.sub(lambda m: m.group(1) or "", sql)


def _same_up_to_columns(rows: Sequence[tuple], expected: Sequence[tuple], ordered: bool) -> bool:
    if not rows and not expected:
        return True
    if len(rows) != len(expected) or len(rows[0]) != len(expected[0]):
        return False
    width = len(expected[0])
    columns = [Counter(row[i] for row in rows) for i in range(width)]
    # a result column can stand for an expected one only if both hold the same values
    options = [[j for j in range(width) if columns[j] == Counter(row[i] for row in expected)] for i in range(width)]
    collect = list if ordered else Counter
    target = collect(expected)
    tried = 0

    def search(order: tuple[int, ...]) -> bool:
        nonlocal tried
        if len(order) == width:
            tried += 1
            return collect(tuple(row[j] for j in order) for row in rows) == target
        return any(tried < _MAX_COLUMN_ORDERS and search((*order, j))
                   for j in options[len(order)] if j not in order)

    return search(())
