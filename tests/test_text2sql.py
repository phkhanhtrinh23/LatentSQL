import json
import sqlite3

import pytest
from sqlglot import exp

from latentsql import Example, load_bird, load_spider
from latentsql.text2sql.execution import execute, execution_match, sorts_result
from latentsql.text2sql.prompt import build_prompt
from latentsql.text2sql.schema import load_schema
from latentsql.text2sql.syntax import parse_query
from latentsql.text2sql.values import retrieve_values

pytest_plugins = ["tests.fixtures"]


def test_schema_items(database):
    assert load_schema(database).items[:5] == ["city", "city.city_id", "city.name", "city.population", "museum"]


def test_every_item_ends_on_its_own_line(example):
    prompt = build_prompt(example)
    for item, end in prompt.item_ends.items():
        line = prompt.user[:end + 1].rsplit("\n", 1)[-1]
        assert prompt.user[end + 1] == "\n"
        assert line == ");" if "." not in item else item.split(".")[1] in line
    assert "`open since`" in prompt.user


def test_values_match_despite_spelling(database):
    question = "How many museums are there in Hill Vally?"
    assert "city.name = 'Hill Valley'" in retrieve_values(Example(question, database))


@pytest.mark.parametrize("sql", ["DELETE FROM city", "CREATE TABLE t (a)", "SELECT nothing FROM city", "",
                                 "SELECT 1; SELECT 2"])
def test_only_one_valid_select_runs(sql, database):
    assert not execute(database, sql).ok


def test_timeout(database):
    endless = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c"
    assert "interrupted" in execute(database, endless, timeout=0.2).error


@pytest.mark.parametrize("predicted, gold, rule, expected", [
    # BIRD compares sets of rows
    ("SELECT city_id FROM museum", "SELECT DISTINCT city_id FROM museum", "bird", True),
    ("SELECT city_id FROM museum", "SELECT DISTINCT city_id FROM museum", "strict", False),
    ("SELECT name, city_id FROM city", "SELECT city_id, name FROM city", "bird", False),
    # Spider permits another order of the columns, and other rows only in the same number
    ("SELECT name, city_id FROM city", "SELECT city_id, name FROM city", "spider", True),
    ("SELECT name FROM city LIMIT 3", "SELECT name FROM city", "spider", False),
    # the order of the rows counts if the gold query sorts
    ("SELECT name FROM city", "SELECT name FROM city ORDER BY name DESC", "strict", False),
    ("SELECT name FROM city", "SELECT name FROM city ORDER BY name DESC", "spider", False),
    ("SELECT name FROM city", "SELECT name FROM city ORDER BY name DESC", "bird", True),
    ("SELECT nothing FROM city", "SELECT name FROM city", "bird", False),
    # without rows, the number of columns still counts
    ("SELECT name FROM city WHERE 0", "SELECT name, city_id FROM city WHERE 0", "strict", False),
])
def test_match_rules(predicted, gold, rule, expected, database):
    assert execution_match(predicted, gold, database, rule) is expected


def test_only_the_outer_order_sorts_the_result():
    assert sorts_result("SELECT a FROM t ORDER BY a")
    assert not sorts_result("SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 1)")
    assert sorts_result("SELECT a FROM t ORDER /* comment */ BY a")
    assert not sorts_result("SELECT a FROM t -- ORDER BY a")
    assert not sorts_result("SELECT 'order by' FROM t")


def test_loaders(tmp_path):
    (tmp_path / "bird.json").write_text(json.dumps([{"question": "q", "db_id": "d", "SQL": "s", "evidence": "e"}]))
    (tmp_path / "spider.json").write_text(json.dumps([{"question": "q", "db_id": "d", "query": "s"}]))
    path = str(tmp_path / "db" / "d" / "d.sqlite")
    assert load_bird(tmp_path / "bird.json", tmp_path / "db") == [Example("q", path, "s", "e", "bird")]
    assert load_spider(tmp_path / "spider.json", tmp_path / "db") == [Example("q", path, "s", "", "spider")]


def test_too_many_rows_are_an_error(database, monkeypatch):
    monkeypatch.setattr("latentsql.text2sql.execution.MAX_ROWS", 3)
    assert execute(database, "SELECT name FROM city LIMIT 3").ok
    assert not execute(database, "SELECT name FROM city").ok


def test_exact_value_ranks_first(database):
    question = "Compare 'Lakwod', 'Oakvile' and Lakewood"
    assert retrieve_values(Example(question, database))[0] == "city.name = 'Lakewood'"


def test_implicit_composite_foreign_key(tmp_path):
    path = str(tmp_path / "keys.sqlite")
    with sqlite3.connect(path) as conn:
        conn.executescript("""CREATE TABLE p (a INT, b INT, PRIMARY KEY (b, a));
                              CREATE TABLE c (x INT, y INT, FOREIGN KEY (x, y) REFERENCES p);""")
    assert {(k.column, k.parent_column) for k in load_schema(path).foreign_keys} == {("x", "b"), ("y", "a")}


def test_quoted_strings_and_negated_like(database):
    tree = parse_query('SELECT name FROM city WHERE name NOT LIKE "Lake%"', load_schema(database))
    assert tree.sql(dialect="sqlite") == "SELECT name FROM city WHERE NOT name LIKE 'Lake%'"
    assert parse_query('SELECT "name" FROM city', load_schema(database)).find(exp.Column).name == "name"
