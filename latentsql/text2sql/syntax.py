"""Syntax trees of SQLite queries, and the tables that their columns belong to."""
from __future__ import annotations

import sqlglot
from sqlglot import exp

from .schema import Schema


def parse_query(sql: str, schema: Schema | None = None) -> exp.Expression:
    """The syntax tree of a query. Raises ``SqlglotError`` if it does not parse.

    ``x NOT LIKE y`` always becomes ``NOT (x LIKE y)``, because this differs between versions of sqlglot.
    With a schema, a quoted name that is not a column becomes a string, as in SQLite: ``name = "Bob"``.
    """
    tree = sqlglot.parse_one(sql, read="sqlite")
    for node in list(tree.find_all(exp.Like, exp.ILike)):
        if node.args.get("negate"):
            positive = node.copy()
            positive.set("negate", None)
            node.replace(exp.Not(this=positive))
    if schema is not None:
        names = {c.name.lower() for t in schema.tables for c in t.columns}
        names |= {alias.alias.lower() for alias in tree.find_all(exp.Alias)}
        for column in list(tree.find_all(exp.Column)):
            if not column.table and getattr(column.this, "quoted", False) and column.name.lower() not in names:
                column.replace(exp.Literal.string(column.name))
    return tree


def from_clause(select: exp.Select) -> exp.Expression | None:
    return select.args.get("from_") or select.args.get("from")      # the key depends on the sqlglot version


def tables_in_scope(select: exp.Select, schema: Schema) -> dict[str, str]:
    """Alias or name -> table, for the tables that a SELECT reads itself."""
    scope = {}
    for clause in (from_clause(select), *(select.args.get("joins") or [])):
        source = clause.this if clause is not None else None
        table = schema.table(source.name) if isinstance(source, exp.Table) else None
        if table is not None:
            scope[(source.alias or source.name).lower()] = table.name
    return scope


def resolve_column(column: exp.Column, schema: Schema) -> tuple[str, str] | None:
    """Table and column of a reference, looked up in the inner scope before the outer ones. None for a
    column that a subquery or an alias defines."""
    select = column.find_ancestor(exp.Select)
    while select is not None:
        scope = tables_in_scope(select, schema)
        if column.table:
            tables = [scope[column.table.lower()]] if column.table.lower() in scope else []
        else:
            tables = list(dict.fromkeys(scope.values()))
        for name in tables:
            found = schema.table(name).column(column.name)
            if found is not None:
                return name, found.name
        select = select.find_ancestor(exp.Select)
    return None
