import pytest

from latentsql import OPERATORS, compile_plan
from latentsql.text2sql.schema import load_schema

pytest_plugins = ["tests.fixtures"]


def test_default_plan_codes(database):
    sql = "WITH t AS (SELECT name AS n FROM city) SELECT n FROM t"
    steps = compile_plan(sql, load_schema(database))
    assert {"Q0", "Q1", "DEFINE_REL_0", "REL_0", "COL_0"} <= {
        op for step in steps for op in step.operators
    }


def plan(sql, database, **kwargs):
    # Clause tests isolate the base operators unless a code family is requested.
    kwargs.setdefault("scopes", False)
    kwargs.setdefault("relations", False)
    return [(set(s.operators), set(s.items)) for s in compile_plan(sql, load_schema(database), **kwargs)]


def test_clauses_become_steps(example, database):
    assert plan(example.gold_sql, database) == [
        ({"FROM", "JOIN", "="}, {"museum", "city", "museum.city_id", "city.city_id"}),
        ({"WHERE", ">"}, {"city.population"}),
        ({"SELECT"}, {"museum.name"}),
        ({"ORDER BY", "DESC", "LIMIT"}, {"museum.visitors"}),
    ]


def test_inner_query_comes_first(database):
    sql = "SELECT name FROM museum WHERE visitors > (SELECT AVG(visitors) FROM museum)"
    assert plan(sql, database) == [
        ({"FROM"}, {"museum"}),
        ({"SELECT", "AVG"}, {"museum.visitors"}),
        ({"FROM"}, {"museum"}),
        ({"WHERE", ">", "subquery"}, {"museum.visitors"}),
        ({"SELECT"}, {"museum.name"}),
    ]


def test_grouping_and_set_operations(database):
    sql = ("SELECT city_id FROM museum GROUP BY city_id HAVING COUNT(*) > 2 "
           "EXCEPT SELECT city_id FROM city WHERE population IS NOT NULL")
    steps = plan(sql, database)
    assert steps[1] == ({"GROUP BY", "HAVING", "COUNT", ">"}, {"museum.city_id"})
    assert steps[-1] == ({"EXCEPT"}, set())


def test_correlated_column_resolves_in_the_outer_query(database):
    sql = "SELECT c.name FROM city c WHERE EXISTS (SELECT 1 FROM museum m WHERE m.city_id = c.city_id)"
    assert "city.city_id" in plan(sql, database)[1][1]


def test_long_plans_are_merged(database):
    sql = "SELECT name FROM museum WHERE visitors > (SELECT AVG(visitors) FROM museum)"
    full, short = plan(sql, database), plan(sql, database, max_steps=2)
    assert len(short) == 2
    assert short[0] == full[0]
    assert short[1][0] == set().union(*(ops for ops, _ in full[1:]))


@pytest.mark.parametrize("sql", ["SELECT FROM WHERE", "DROP TABLE city"])
def test_other_statements_have_no_plan(sql, database):
    assert plan(sql, database) == []


def test_operator_names_are_unique():
    assert len(set(OPERATORS)) == len(OPERATORS) == 37


def test_order_and_limit_of_a_set_operation(database):
    sql = "SELECT name FROM city UNION SELECT name FROM museum ORDER BY name DESC LIMIT 3"
    assert plan(sql, database)[-1] == ({"UNION", "ORDER BY", "DESC", "LIMIT"}, set())


def test_negated_like(database):
    assert plan("SELECT name FROM city WHERE name NOT LIKE 'Lake%'", database)[1] == (
        {"WHERE", "NOT", "LIKE"}, {"city.name"})


def test_scope_references(database):
    sql = ("SELECT name FROM city WHERE city_id IN (SELECT city_id FROM museum) "
           "OR population > (SELECT AVG(population) FROM city)")
    steps = plan(sql, database, scopes=True)
    assert {"Q0", "REF_Q1", "REF_Q2"} <= steps[-2][0]
    assert "Q1" in steps[0][0] and "Q2" in steps[2][0]


@pytest.mark.parametrize("source", [
    "WITH totals AS (SELECT SUM(visitors) AS amount FROM museum) SELECT amount FROM totals",
    "SELECT t.amount FROM (SELECT SUM(visitors) AS amount FROM museum) AS t",
])
def test_relation_binding(source, database):
    steps = plan(source, database, relations=True)
    assert {"DEFINE_REL_0", "DEFINE_COL_0"} <= steps[1][0]
    assert "REL_0" in steps[2][0]
    assert "COL_0" in steps[3][0]
    assert not steps[3][1]


def test_set_scopes(database):
    steps = plan("SELECT name FROM museum UNION SELECT name FROM city", database, scopes=True)
    assert {"Q0", "REF_Q1", "REF_Q2", "UNION"} == steps[-1][0]


def test_slot_overflow(database):
    cols = ", ".join(f"name AS x{i}" for i in range(17))
    steps = plan(f"SELECT x16 FROM (SELECT {cols} FROM city) t", database, relations=True)
    assert "DEFINE_COL_OTHER" in steps[1][0]
    assert "COL_OTHER" in steps[-1][0]


def test_duplicate_alias_does_not_discard_the_plan(database):
    sql = "SELECT COUNT(*) FROM city JOIN city ON city.city_id = city.city_id"
    assert plan(sql, database, scopes=True, relations=True)[0][0] == {"Q0", "FROM", "JOIN", "="}
