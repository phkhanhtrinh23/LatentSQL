"""Counterexample search with VeriEQL, a bounded equivalence checker for SQL queries.

VeriEQL pins old versions of its dependencies, so it runs in an environment of its own, in one
long-lived process (``verieql_worker.py``).
"""
from __future__ import annotations

import json
import os
import re
import select
import sqlite3
import subprocess
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from sqlglot import exp
from sqlglot.errors import SqlglotError

from ..text2sql.execution import execute, same_rows, sorts_result
from ..text2sql.schema import Schema, Table, connect, load_schema, quoted
from ..text2sql.syntax import parse_query
from .instances import violated_keys

_WORKER = Path(__file__).with_name("verieql_worker.py")
_START_SECONDS = 180


class VeriEQL:
    """``interpreter``: the Python executable of the environment in which VeriEQL is installed.
    ``source``: folder of its source code. ``rows``: maximum rows per table of a counterexample.
    ``timeout``: seconds per search."""

    def __init__(self, interpreter: str, source: str, rows: int = 5, timeout: float = 10.0):
        self.interpreter, self.source, self.rows, self.timeout = interpreter, source, rows, timeout
        self._process: subprocess.Popen | None = None
        self._buffer = b""

    def search(self, database: str, predicted: str, gold: str, path: str) -> bool:
        """Look for a database on which the two queries disagree, and write it to ``path``. False if
        none is found in time or if VeriEQL does not support a query."""
        schema = load_schema(database)
        tables = _tables_of(predicted, gold, schema)
        queries = [_standard(gold, schema), _standard(predicted, schema)]
        answer = self._ask({
            "queries": queries,
            "rows": self.rows,
            "constraints": _constraints(schema, tables),
            "schema": {t.name.upper(): {c.name.upper(): _type(c.type) for c in t.columns} for t in tables}})
        if answer.get("state") != "NEQ" or not answer.get("tables"):
            return False
        if _write(path, database, tables, answer["tables"], " ".join(queries)) and not violated_keys(path):
            expected, result = execute(path, gold), execute(path, predicted)
            if expected.ok and not same_rows(result, expected, sorts_result(gold)):
                return True
        Path(path).unlink(missing_ok=True)
        return False

    def close(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.communicate()
            self._process = None
        self._buffer = b""

    def _ask(self, request: dict[str, Any]) -> dict[str, Any]:
        """One request and its answer. A process that ends or overruns the time limit gives an empty
        answer and is replaced at the next request."""
        if self._process is None:
            self._start()
        try:
            self._process.stdin.write(json.dumps(request).encode() + b"\n")
            self._process.stdin.flush()
            line = self._read_line(self.timeout)
        except BrokenPipeError:
            line = None
        if line is None:
            self.close()
            return {}
        return json.loads(line)

    def _start(self) -> None:
        self._process = subprocess.Popen([self.interpreter, str(_WORKER), self.source],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        first = json.loads(self._read_line(_START_SECONDS) or "{}")
        if first.get("state") != "ready":
            self.close()
            raise RuntimeError(f"VeriEQL does not work with {self.interpreter} and {self.source}: "
                               f"{first.get('error', 'no answer to a small example')}")

    def _read_line(self, seconds: float) -> bytes | None:
        deadline = time.monotonic() + seconds
        output = self._process.stdout
        while b"\n" not in self._buffer:
            ready, _, _ = select.select([output], [], [], max(0.0, deadline - time.monotonic()))
            chunk = os.read(output.fileno(), 1 << 16) if ready else b""
            if not chunk:
                return None
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        return line


def _standard(sql: str, schema: Schema) -> str:
    """The query with its strings in single quotes, as VeriEQL needs them."""
    try:
        return parse_query(sql, schema).sql(dialect="sqlite") if '"' in sql else sql
    except SqlglotError:
        return sql


def _tables_of(predicted: str, gold: str, schema: Schema) -> list[Table]:
    names: set[str] = set()
    for sql in (predicted, gold):
        try:
            names |= {t.name.lower() for t in parse_query(sql).find_all(exp.Table)}
        except SqlglotError:
            continue
    return [t for t in schema.tables if t.name.lower() in names]


def _type(declared: str) -> str:
    """The VeriEQL type of a column. VeriEQL treats all numbers as integers."""
    if "DATE" in declared or "TIME" in declared:
        return "DATE"
    if "BOOL" in declared:
        return "BOOLEAN"
    return "VARCHAR" if any(t in declared for t in ("CHAR", "TEXT", "CLOB", "STRING")) else "INT"


def _constraints(schema: Schema, tables: list[Table]) -> list[dict]:
    def attribute(table: str, column: str) -> dict[str, str]:
        return {"value": f"{table.upper()}__{column.upper()}"}

    primary = [{"primary": [attribute(t.name, c.name) for c in t.columns if c.primary_key]}
               for t in tables if any(c.primary_key for c in t.columns)]
    names = {t.name.lower() for t in tables}
    foreign = [{"foreign": [attribute(k.table, k.column), attribute(k.parent_table, k.parent_column)]}
               for k in schema.foreign_keys if {k.table.lower(), k.parent_table.lower()} <= names]
    return primary + foreign


def _write(path: str, database: str, tables: list[Table], rows: dict[str, list[dict[str, str]]],
           queries: str) -> bool:
    """Write the rows of a counterexample with the original tables and their unique indexes."""
    Path(path).unlink(missing_ok=True)
    # VeriEQL changes strings to upper case; the queries hold the original spelling
    spelling = {s.upper(): s for s in re.findall(r"'((?:[^']|'')*)'", queries)}
    rows = {name.upper(): table_rows for name, table_rows in rows.items()}
    with closing(connect(database)) as source, closing(sqlite3.connect(path)) as conn:
        try:
            for table in tables:
                for (definition,) in source.execute(
                        "SELECT sql FROM sqlite_master WHERE tbl_name = ? AND (type = 'table' OR type = 'index' "
                        "AND sql LIKE 'CREATE UNIQUE%') ORDER BY type DESC", (table.name,)):
                    conn.execute(definition)
                names = {c.name.upper(): c.name for c in table.columns}
                for row in rows.get(table.name.upper(), []):
                    values = {names[c.upper()]: _value(v, spelling) for c, v in row.items() if c.upper() in names}
                    conn.execute(f"INSERT INTO {quoted(table.name)} ({', '.join(map(quoted, values))}) "
                                 f"VALUES ({', '.join('?' * len(values))})", tuple(values.values()))
            conn.commit()
        except sqlite3.Error:
            return False
    return True


def _value(literal: str | None, spelling: dict[str, str]) -> Any:
    """The Python value of an SQL literal as VeriEQL prints it."""
    if literal is None or literal.upper() == "NULL":
        return None
    if len(literal) >= 2 and literal[0] == literal[-1] == "'":
        return spelling.get(literal[1:-1].upper(), literal[1:-1]).replace("''", "'")
    for number in (int, float):
        try:
            return number(literal)
        except ValueError:
            continue
    return literal
