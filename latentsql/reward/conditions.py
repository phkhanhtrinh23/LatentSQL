"""What a gold query tests: comparisons with constants, join keys, and its one-edit variants."""
from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from sqlglot import exp

from ..text2sql.schema import Schema
from ..text2sql.syntax import parse_query, resolve_column

_OPERATORS = {exp.EQ: "=", exp.NEQ: "!=", exp.GT: ">", exp.GTE: ">=", exp.LT: "<", exp.LTE: "<="}
_MIRRORED = {"=": "=", "!=": "!=", ">": "<", ">=": "<=", "<": ">", "<=": ">="}
_FLIPPED = {exp.EQ: exp.NEQ, exp.NEQ: exp.EQ, exp.GT: exp.GTE, exp.GTE: exp.GT, exp.LT: exp.LTE, exp.LTE: exp.LT}


@dataclass(frozen=True)
class Comparison:
    """``column operator constant``. BETWEEN is written as two comparisons."""

    table: str
    column: str
    operator: str
    constant: Any

    def holds(self, value: Any) -> bool:
        if isinstance(value, str) != isinstance(self.constant, str):
            return False
        return {"=": value == self.constant, "!=": value != self.constant,
                ">": value > self.constant, ">=": value >= self.constant,
                "<": value < self.constant, "<=": value <= self.constant}[self.operator]


@dataclass(frozen=True)
class JoinKey:
    """``table.column = joined_table.joined_column``. The joined table is the one that JOIN adds."""

    table: str
    column: str
    joined_table: str
    joined_column: str


def comparisons(sql: str, schema: Schema) -> list[Comparison]:
    tree = parse_query(sql, schema)
    found = []
    for node in tree.find_all(*_OPERATORS):
        left, right, operator = node.this, node.expression, _OPERATORS[type(node)]
        if _constant(left) is not None:
            left, right, operator = right, left, _MIRRORED[operator]
        found.append(_comparison(left, operator, right, schema))
    for node in tree.find_all(exp.Between):
        found.append(_comparison(node.this, ">=", node.args["low"], schema))
        found.append(_comparison(node.this, "<=", node.args["high"], schema))
    return [c for c in found if c is not None]


def join_keys(sql: str, schema: Schema) -> list[JoinKey]:
    tree = parse_query(sql, schema)
    found = []
    for join in tree.find_all(exp.Join):
        condition = join.args.get("on")
        for equality in condition.find_all(exp.EQ) if condition else ():
            sides = [resolve_column(c, schema) for c in (equality.this, equality.expression)
                     if isinstance(c, exp.Column)]
            if len(sides) < 2 or None in sides or sides[0][0] == sides[1][0]:
                continue
            if sides[0][0].lower() == join.this.name.lower():
                sides.reverse()
            found.append(JoinKey(*sides[0], *sides[1]))
    return found


def one_edit_variants(sql: str, rng: random.Random, limit: int = 12) -> list[str]:
    """Copies of a query with one edit: a flipped comparison, a shifted constant, AND for OR, or another
    join type. Each kind of edit is represented as far as the query allows."""
    tree = parse_query(sql)
    edits = ((tuple(_FLIPPED), _flip), ((exp.Literal,), _shift), ((exp.And, exp.Or), _swap), ((exp.Join,), _rejoin))
    kinds = [list(_edited(tree, types, edit)) for types, edit in edits]
    for variants in kinds:
        rng.shuffle(variants)
    mixed = [variants[i] for i in range(max(map(len, kinds))) for variants in kinds if i < len(variants)]
    return mixed[:limit]


def _edited(tree: exp.Expression, types: tuple[type, ...], edit: Callable[[exp.Expression], bool]) -> Iterator[str]:
    """The query after each possible edit of a node of the given types."""
    for i in range(len(list(tree.find_all(*types)))):
        copy = tree.copy()
        if edit(list(copy.find_all(*types))[i]):
            yield copy.sql(dialect="sqlite")


def _flip(node: exp.Expression) -> bool:
    node.replace(_FLIPPED[type(node)](this=node.this.copy(), expression=node.expression.copy()))
    return True


def _shift(node: exp.Expression) -> bool:
    if node.is_string or not node.this.isdigit():
        return False
    node.set("this", str(int(node.this) + 1))
    return True


def _swap(node: exp.Expression) -> bool:
    other = exp.Or if isinstance(node, exp.And) else exp.And
    node.replace(other(this=node.this.copy(), expression=node.expression.copy()))
    return True


def _rejoin(node: exp.Expression) -> bool:
    if not node.args.get("on"):
        return False
    node.set("side", None if node.side.upper() == "LEFT" else "LEFT")
    node.set("kind", None)
    return True


def _comparison(column: exp.Expression, operator: str, constant: exp.Expression, schema: Schema) -> Comparison | None:
    value = _constant(constant)
    if not isinstance(column, exp.Column) or value is None:
        return None
    resolved = resolve_column(column, schema)
    return None if resolved is None else Comparison(*resolved, operator, value)


def _constant(node: exp.Expression) -> Any:
    if isinstance(node, exp.Neg):
        value = _constant(node.this)
        return -value if isinstance(value, (int, float)) else None
    if not isinstance(node, exp.Literal):
        return None
    if node.is_string:
        return node.this
    return int(node.this) if node.this.isdigit() else float(node.this)
