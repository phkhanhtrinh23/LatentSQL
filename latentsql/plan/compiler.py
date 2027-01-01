"""Compile a gold query into its logical plan.

Inner queries come first. Each query contributes the steps FROM (with its joins), WHERE, GROUP BY
(with HAVING), SELECT, and ORDER BY (with LIMIT), and a set operation follows its two queries. A step
is the set of operators, tables and columns that occur in its clause. Constants are left out. By default, symbolic slots track query scopes,
intermediate relations and their named outputs.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from sqlglot import exp
from sqlglot.errors import SqlglotError

from ..text2sql.schema import Schema
from ..text2sql.syntax import from_clause, parse_query, resolve_column, tables_in_scope
from .bindings import annotate, slot
from .operators import operator_of

_QUERY = (exp.Select, exp.SetOperation)


@dataclass(frozen=True)
class Step:
    """One plan step: operators, and schema items written as ``table`` or ``table.column``."""

    operators: tuple[str, ...]
    items: tuple[str, ...] = ()


Plan = tuple[Step, ...]


def compile_plan(sql: str, schema: Schema, max_steps: int = 8, *,
                 scopes: bool = True, relations: bool = True) -> Plan:
    """The plan of a query. Steps beyond ``max_steps`` are merged into the last one. A query that does
    not parse, or is not a SELECT, has the empty plan."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    try:
        tree = parse_query(sql, schema)
        if scopes or relations:
            annotate(tree, scopes, relations)
    except SqlglotError:
        return ()
    steps = tuple(_query_steps(tree, schema))
    return cap_plan(steps, max_steps)


def cap_plan(steps: Plan, max_steps: int) -> Plan:
    """Keep the first K-1 steps and union the rest."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if len(steps) <= max_steps:
        return steps
    rest = steps[max_steps - 1:]
    merged = _step([o for s in rest for o in s.operators], [i for s in rest for i in s.items])
    return (*steps[:max_steps - 1], merged)


def _query_steps(node: exp.Expression, schema: Schema) -> Iterator[Step]:
    prefix = [slot("Q", node.meta["qid"])] if "qid" in node.meta else []
    definitions = node.meta.get("definitions", [])
    if isinstance(node, exp.SetOperation):
        for side in (node.this, node.expression):
            yield from _query_steps(side.unnest(), schema)
        order, limit = node.args.get("order"), node.args.get("limit")
        refs = [slot("REF_Q", side.unnest().meta["qid"]) for side in (node.this, node.expression)
                if "qid" in side.unnest().meta]
        yield _clause_step([*prefix, type(node).__name__.upper(), *refs, *definitions,
                            *_order_operators(order, limit)], [order], schema)
    elif isinstance(node, exp.Select):
        for inner in _nested_queries(node):
            yield from _query_steps(inner, schema)
        for step in _select_steps(node, schema):
            extra = definitions if step.operators[0] == "SELECT" else []
            yield _step([*prefix, *step.operators, *extra], step.items)


def _select_steps(select: exp.Select, schema: Schema) -> Iterator[Step]:
    joins = select.args.get("joins") or []
    where, group, having, order, limit = (select.args.get(k) for k in ("where", "group", "having", "order", "limit"))

    operators = ["FROM"] + ["JOIN"] * bool(joins) + ["LEFT JOIN"] * any(j.side.upper() == "LEFT" for j in joins)
    operators.extend(select.meta.get("sources", []))
    sources = [from_clause(select), *(j.args.get("on") for j in joins),
               *(j.this for j in joins if not isinstance(j.this, exp.Table) or j.this.meta.get("links"))]
    yield _clause_step(operators, sources, schema, tables_in_scope(select, schema).values())
    if where:
        yield _clause_step(["WHERE"], [where], schema)
    if group or having:
        yield _clause_step(["GROUP BY"] + ["HAVING"] * bool(having), [group, having], schema)
    yield _clause_step(["SELECT"] + ["DISTINCT"] * bool(select.args.get("distinct")), select.expressions, schema)
    if order or limit:
        yield _clause_step(_order_operators(order, limit), [order], schema)


def _order_operators(order: exp.Expression | None, limit: exp.Expression | None) -> list[str]:
    return ["ORDER BY"] * bool(order) + ["LIMIT"] * bool(limit)


def _clause_step(operators: list[str], clauses: Sequence[exp.Expression | None], schema: Schema,
                 tables: Sequence[str] = ()) -> Step:
    """The operators and schema items of some clauses, without those of the queries nested in them."""
    operators, items = list(operators), list(tables)
    for clause in clauses:
        for node in _walk_without_queries(clause):
            if node.meta.get("links"):
                operators.extend(node.meta["links"])
                continue
            operators.extend(slot("REF_Q", child.meta["qid"]) for child in node.iter_expressions()
                             if "qid" in child.meta)
            if isinstance(node, exp.Column):
                resolved = resolve_column(node, schema)
                items += [".".join(resolved)] if resolved else []
                continue
            operators += filter(None, [operator_of(node)])
            if isinstance(node, exp.Ordered) and node.args.get("desc"):
                operators.append("DESC")
            if any(isinstance(child, _QUERY) for child in node.iter_expressions()):
                operators.append("subquery")
    return _step(operators, items)


def _step(operators: Sequence[str], items: Sequence[str]) -> Step:
    return Step(tuple(dict.fromkeys(operators)), tuple(dict.fromkeys(items)))


def _walk_without_queries(node: exp.Expression | None) -> Iterator[exp.Expression]:
    if node is None:
        return
    yield node
    for child in node.iter_expressions():
        if not isinstance(child, _QUERY):
            yield from _walk_without_queries(child)


def _nested_queries(node: exp.Expression) -> Iterator[exp.Expression]:
    """The queries directly nested in a node, in the order of the text."""
    for child in node.iter_expressions():
        if isinstance(child, _QUERY):
            yield child
        else:
            yield from _nested_queries(child)
