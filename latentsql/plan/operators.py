"""The 37 operators that a plan step can hold."""
from __future__ import annotations

from sqlglot import exp

CLAUSES = ("FROM", "JOIN", "LEFT JOIN", "WHERE", "GROUP BY", "HAVING", "SELECT", "DISTINCT", "ORDER BY", "DESC",
           "LIMIT")
AGGREGATES = ("COUNT", "SUM", "AVG", "MIN", "MAX")
PREDICATES = ("=", "!=", ">", "<", "IN", "NOT", "LIKE", "BETWEEN", "OR", "IS NULL")
EXPRESSIONS = ("+", "-", "*", "/", "CASE", "CAST", "function")
QUERIES = ("subquery", "UNION", "INTERSECT", "EXCEPT")

OPERATORS = CLAUSES + AGGREGATES + PREDICATES + EXPRESSIONS + QUERIES

_BY_NODE: tuple[tuple[tuple[type, ...], str], ...] = (
    ((exp.Distinct,), "DISTINCT"),
    ((exp.Count,), "COUNT"),
    ((exp.Sum,), "SUM"),
    ((exp.Avg,), "AVG"),
    ((exp.Min,), "MIN"),
    ((exp.Max,), "MAX"),
    ((exp.Case, exp.If), "CASE"),
    ((exp.Cast,), "CAST"),
    ((exp.Add,), "+"),
    ((exp.Sub,), "-"),
    ((exp.Mul,), "*"),
    ((exp.Div,), "/"),
    ((exp.EQ,), "="),
    ((exp.NEQ,), "!="),
    ((exp.GT, exp.GTE), ">"),
    ((exp.LT, exp.LTE), "<"),
    ((exp.In,), "IN"),
    ((exp.Not,), "NOT"),
    ((exp.Like, exp.ILike, exp.Glob), "LIKE"),
    ((exp.Between,), "BETWEEN"),
    ((exp.Or,), "OR"),
    ((exp.Is,), "IS NULL"),
    ((exp.Subquery,), "subquery"),
)


def operator_of(node: exp.Expression) -> str | None:
    """The operator that a node of the syntax tree stands for. A conjunction has none, because it is
    the default within a step."""
    for types, name in _BY_NODE:
        if isinstance(node, types):
            return name
    if isinstance(node, exp.Func) and not isinstance(node, exp.And):
        return "function"
    return None
