"""Dense reward R_atomic: overlap of the atomic operations of two queries, following FINER-SQL.

The operations are coarse on purpose. A selected expression counts by its first column, and columns are
named without their table. The reward for a correct result does not depend on them.
"""
from __future__ import annotations

import functools
from collections.abc import Iterator

from sqlglot import exp
from sqlglot.errors import SqlglotError

from ..text2sql.schema import Schema
from ..text2sql.syntax import parse_query

_AGGREGATES = (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max)


def atomic_reward(predicted: str, gold: str, schema: Schema | None = None) -> float:
    """0.05 J + 0.75 J^0.2 for the Jaccard overlap J of the atomic operations, between 0 and 0.8."""
    a, b = atomic_operations(predicted, schema), atomic_operations(gold, schema)
    if not a or not b:
        return 0.0
    overlap = len(a & b) / len(a | b)
    return 0.05 * overlap + 0.75 * overlap ** 0.2


@functools.lru_cache(maxsize=50_000)
def atomic_operations(sql: str, schema: Schema | None = None) -> frozenset[str]:
    """Tables, joins, selected columns, predicates with their constants, grouping, sorting, limits and
    set operations. Aliases do not matter. A query that does not parse has none. The schema tells a string
    in double quotes from a column."""
    try:
        tree = parse_query(sql, schema)
    except SqlglotError:
        return frozenset()
    parts = (_tables_and_joins, _selections, _filters, _groups_and_order, _query_structure)
    return frozenset(operation for part in parts for operation in part(tree))


def _tables_and_joins(tree: exp.Expression) -> Iterator[str]:
    for table in tree.find_all(exp.Table):
        yield f"TABLE({table.name.lower()})"
    for join in tree.find_all(exp.Join):
        yield f"JOIN({(join.kind or join.side or 'INNER').upper()})"
        if join.args.get("on"):
            for name in _columns(join.args["on"]):
                yield f"JOIN_KEY({name})"


def _selections(tree: exp.Expression) -> Iterator[str]:
    for select in tree.find_all(exp.Select):
        if select.args.get("distinct"):
            yield "DISTINCT"
        for expression in select.expressions:
            if isinstance(expression, exp.Star):
                yield "SELECT(*)"
                continue
            column = next(iter(_columns(expression)), "expr")
            aggregate = expression.find(*_AGGREGATES)
            if aggregate is None:
                yield f"SELECT({column})"
            else:
                distinct = "DISTINCT " if aggregate.find(exp.Distinct) else ""
                yield f"AGG({type(aggregate).__name__.upper()},{distinct}{column})"


def _filters(tree: exp.Expression) -> Iterator[str]:
    for clause in tree.find_all(exp.Where, exp.Having):
        if isinstance(clause, exp.Having):
            yield "HAVING"
        if clause.find(exp.Or):
            yield "OR"
        for predicate in clause.find_all(exp.Predicate):
            columns = _columns(predicate)
            # an EXISTS or a quantified subquery contributes the operations of its own SELECT
            if not columns or isinstance(predicate, (exp.SubqueryPredicate, exp.Exists)):
                continue
            negation = "NOT " if isinstance(predicate.parent, exp.Not) else ""
            name = type(predicate).__name__.upper()
            yield f"WHERE({negation}{name},{'|'.join(columns)},{_constants(predicate)})"


def _groups_and_order(tree: exp.Expression) -> Iterator[str]:
    for group in tree.find_all(exp.Group):
        for expression in group.expressions:
            yield f"GROUP_BY({expression.name.lower() or 'expr'})"
    for order in tree.find_all(exp.Order):
        for expression in order.expressions:
            direction = "DESC" if expression.args.get("desc") else "ASC"
            yield f"ORDER_BY({next(iter(_columns(expression)), 'expr')},{direction})"


def _query_structure(tree: exp.Expression) -> Iterator[str]:
    for limit in tree.find_all(exp.Limit, exp.Offset):
        yield f"{type(limit).__name__.upper()}({_constants(limit)})"
    for _ in tree.find_all(exp.Subquery):
        yield "SUBQUERY"
    for operation in tree.find_all(exp.SetOperation):
        yield type(operation).__name__.upper()


def _columns(node: exp.Expression) -> list[str]:
    return [column.name.lower() for column in node.find_all(exp.Column) if column.name]


def _constants(node: exp.Expression) -> str:
    return "|".join(sorted(_constant(c) for c in node.find_all(exp.Literal, exp.Null, exp.Boolean)))


def _constant(node: exp.Expression) -> str:
    if not isinstance(node, exp.Literal):
        return node.sql().upper()
    if node.is_string:
        return repr(node.this)
    number = float(node.this)
    return repr(-number if isinstance(node.parent, exp.Neg) else number)
