"""Schema of a SQLite database, and its text in the prompt."""
from __future__ import annotations

import functools
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field

N_EXAMPLES = 3
MAX_EXAMPLE_CHARS = 40

_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*$")
_KEYWORDS = frozenset("""
    add all alter and as asc begin between by case cast check collate column commit constraint
    create cross current_date current_time current_timestamp default delete desc distinct drop else
    end escape except exists foreign from full group having if in index inner insert intersect into
    is join key left like limit match natural not null of offset on or order outer primary
    references right rollback select set table then to transaction trigger union unique update using
    values view when where with""".split())


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    primary_key: bool = False
    not_null: bool = False
    examples: tuple[str, ...] = ()

    @property
    def is_numeric(self) -> bool:
        return any(t in self.type for t in ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC"))


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]

    def column(self, name: str) -> Column | None:
        return next((c for c in self.columns if c.name.lower() == name.lower()), None)


@dataclass(frozen=True)
class ForeignKey:
    table: str
    column: str
    parent_table: str
    parent_column: str


@dataclass(frozen=True)
class Schema:
    path: str
    tables: tuple[Table, ...]
    foreign_keys: tuple[ForeignKey, ...] = ()

    def table(self, name: str) -> Table | None:
        return next((t for t in self.tables if t.name.lower() == name.lower()), None)

    @property
    def items(self) -> list[str]:
        """The schema items: every table (``table``) followed by its columns (``table.column``)."""
        return [item for t in self.tables
                for item in (t.name, *(f"{t.name}.{c.name}" for c in t.columns))]


@dataclass(frozen=True)
class SchemaText:
    text: str
    #: schema item -> position of the last character of the line that describes it
    ends: dict[str, int] = field(default_factory=dict)


def connect(path: str) -> sqlite3.Connection:
    """A read-only connection that tolerates text which is not valid UTF-8."""
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
    return conn


def quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@functools.lru_cache(maxsize=1024)
def load_schema(path: str) -> Schema:
    """Tables, columns, keys and a few example values per column."""
    with closing(connect(path)) as conn:
        names = [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        tables = tuple(Table(name, _columns(conn, name)) for name in names)
        keys = tuple(key for name in names for key in _foreign_keys(conn, name))
    return Schema(path, tables, keys)


def _columns(conn: sqlite3.Connection, table: str) -> tuple[Column, ...]:
    return tuple(
        Column(name, (declared or "TEXT").upper(), bool(pk), bool(not_null), _examples(conn, table, name))
        for _, name, declared, not_null, _, pk in conn.execute(f"PRAGMA table_info({quoted(table)})").fetchall())


def _examples(conn: sqlite3.Connection, table: str, column: str) -> tuple[str, ...]:
    rows = conn.execute(f"SELECT DISTINCT {quoted(column)} FROM {quoted(table)} "
                        f"WHERE {quoted(column)} IS NOT NULL LIMIT {N_EXAMPLES}")
    values = (str(row[0]) for row in rows)
    return tuple(v if len(v) <= MAX_EXAMPLE_CHARS else v[:MAX_EXAMPLE_CHARS - 3] + "..." for v in values)


def _foreign_keys(conn: sqlite3.Connection, table: str) -> list[ForeignKey]:
    keys = []
    for _, i, parent, column, parent_column, *_ in conn.execute(f"PRAGMA foreign_key_list({quoted(table)})").fetchall():
        if parent_column is None:                    # the declaration names only the parent table
            info = conn.execute(f"PRAGMA table_info({quoted(parent)})")
            primary = [name for position, name in sorted((row[5], row[1]) for row in info) if position]
            if i >= len(primary):
                continue
            parent_column = primary[i]
        keys.append(ForeignKey(table, column, parent, parent_column))
    return keys


def render_schema(schema: Schema) -> SchemaText:
    """``CREATE TABLE`` statements with one line per column: name, type and example values."""
    lines: list[str] = []
    ends: dict[str, int] = {}
    length = 0

    def add(line: str, item: str | None = None) -> None:
        nonlocal length
        lines.append(line)
        length += len(line) + 1
        if item is not None:
            ends[item] = length - 2

    for table in schema.tables:
        keys = [k for k in schema.foreign_keys if k.table == table.name]
        add(f"CREATE TABLE {_in_prompt(table.name)} (")
        for i, column in enumerate(table.columns):
            comma = "," if keys or i < len(table.columns) - 1 else ""
            add(_column_line(column) + comma, f"{table.name}.{column.name}")
        for i, key in enumerate(keys):
            add(f"  FOREIGN KEY ({_in_prompt(key.column)}) REFERENCES "
                f"{_in_prompt(key.parent_table)}({_in_prompt(key.parent_column)})"
                + ("," if i < len(keys) - 1 else ""))
        add(");", table.name)
    return SchemaText("\n".join(lines), ends)


def _column_line(column: Column) -> str:
    line = f"  {_in_prompt(column.name)} {column.type}"
    if column.primary_key:
        line += " PRIMARY KEY"
    if column.examples:
        line += "  -- examples: " + ", ".join(repr(e) for e in column.examples)
    return line


def _in_prompt(name: str) -> str:
    """The name as a query has to write it."""
    return name if _PLAIN_NAME.match(name) and name.lower() not in _KEYWORDS else "`" + name.replace("`", "``") + "`"
