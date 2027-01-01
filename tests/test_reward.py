import itertools
import os
import random
import shutil
import sqlite3

import pytest

from latentsql import Example, ExecutionReward, RewardConfig
from latentsql.reward.atomic import atomic_operations, atomic_reward
from latentsql.reward.conditions import Comparison, JoinKey, comparisons, join_keys, one_edit_variants
from latentsql.reward.instances import build_instances, violated_keys
from latentsql.text2sql.execution import execute
from latentsql.text2sql.schema import load_schema

pytest_plugins = ["tests.fixtures"]


def test_atomic_reward_ignores_aliases_and_counts_overlap(example):
    renamed = example.gold_sql.replace("T1", "m").replace("T2", "c")
    assert atomic_reward(renamed, example.gold_sql) == pytest.approx(0.8)
    assert 0 < atomic_reward("SELECT name FROM museum", example.gold_sql) < 0.8
    assert atomic_reward("not a query (", example.gold_sql) == 0.0


def test_constants_are_part_of_the_operations():
    a, b, c = (atomic_operations(f"SELECT x FROM t WHERE y > {v}") for v in ("5", "5.0", "-5"))
    assert a == b != c


def test_conditions_of_the_gold_query(example, database):
    schema = load_schema(database)
    assert comparisons(example.gold_sql, schema) == [Comparison("city", "population", ">", 1000)]
    assert join_keys(example.gold_sql, schema) == [JoinKey("museum", "city_id", "city", "city_id")]
    reversed_sides = comparisons("SELECT name FROM city WHERE 10 >= population AND city_id BETWEEN 1 AND 3", schema)
    assert Comparison("city", "population", "<=", 10) in reversed_sides
    assert Comparison("city", "city_id", ">=", 1) in reversed_sides


def test_conditions_belong_to_the_table_of_their_own_query(database):
    sql = ('SELECT a.name FROM city a WHERE a.name = "Lakewood" AND EXISTS '
           "(SELECT 1 FROM museum a WHERE a.visitors > 7 AND name = 'Museum 1')")
    assert set(comparisons(sql, load_schema(database))) == {
        Comparison("city", "name", "=", "Lakewood"), Comparison("museum", "visitors", ">", 7),
        Comparison("museum", "name", "=", "Museum 1")}


def test_double_quoted_strings_are_the_same_operations(database):
    a, b = (atomic_operations(f"SELECT city_id FROM city WHERE name = {v}", load_schema(database))
            for v in ("'Lakewood'", '"Lakewood"'))
    assert a == b


def test_one_edit_variants_cover_every_kind_of_edit(example):
    variants = one_edit_variants(example.gold_sql, random.Random(0))
    assert example.gold_sql not in variants
    assert any("LEFT JOIN" in v for v in variants)
    assert any(">= 1000" in v for v in variants)
    assert any("1001" in v for v in variants)


def test_instances_keep_the_keys_and_separate_a_wrong_query(example, database, tmp_path):
    before = open(database, "rb").read()
    instances = build_instances(database, example.gold_sql, tmp_path)
    assert len(instances) == 5
    assert all(not violated_keys(path) for path in instances)
    assert open(database, "rb").read() == before
    # a city with exactly 1000 inhabitants decides between > and >=
    boundary = [execute(p, "SELECT COUNT(*) FROM city WHERE population = 1000").rows[0][0] for p in instances]
    assert max(boundary) == 2


def test_instances_are_the_same_every_time(example, database, tmp_path):
    first, second = (build_instances(database, example.gold_sql, tmp_path / name) for name in ("a", "b"))
    for a, b in zip(first, second):
        assert list(sqlite3.connect(a).iterdump()) == list(sqlite3.connect(b).iterdump())


class CountingVerifier:
    """Returns a database with only the first museum for the queries it is given in advance."""

    def __init__(self, wrong):
        self.wrong, self.calls = wrong, []

    def search(self, database, predicted, gold, path):
        self.calls.append(predicted)
        if predicted not in self.wrong:
            return False
        shutil.copyfile(database, path)
        with sqlite3.connect(path) as conn:
            conn.execute("DELETE FROM museum WHERE museum_id > 1")
        return True


GOLD = "SELECT COUNT(*) FROM museum"
CONSTANT = "SELECT 20"
SAME = "SELECT COUNT(museum_id) FROM museum"


@pytest.fixture
def counting(database):
    return Example("How many museums are there?", database, GOLD, match_rule="bird")


def test_right_result_for_the_wrong_reason_loses_the_reward(counting, tmp_path):
    scores = ExecutionReward(tmp_path).score(counting, [GOLD, SAME, CONSTANT, "SELECT 3"])
    assert scores[0] == pytest.approx(1.8)
    assert 1 < scores[1] < 1.8
    assert scores[2] < 1 and scores[3] < 1


def test_counterexamples_join_the_pool_and_hold_for_the_whole_group(counting, tmp_path):
    # without initial instances, only the verifier can tell the constant from the count
    config = RewardConfig(initial_instances=0)
    for i, order in enumerate(itertools.permutations([GOLD, SAME, CONSTANT])):
        verifier = CountingVerifier({CONSTANT})
        reward = ExecutionReward(tmp_path / str(i), verifier, config)
        scores = dict(zip(order, reward.score(counting, order)))
        assert scores[GOLD] > 1 and scores[SAME] > 1 and scores[CONSTANT] < 1
        assert GOLD not in verifier.calls
        calls = len(verifier.calls)
        assert reward.score(counting, [CONSTANT])[0] < 1 and len(verifier.calls) == calls


def test_pool_limit_and_cleanup(counting, tmp_path):
    verifier = CountingVerifier({CONSTANT})
    reward = ExecutionReward(tmp_path, verifier, RewardConfig(initial_instances=0, max_instances=0))
    assert reward.score(counting, [CONSTANT])[0] >= 1 and not verifier.calls
    ExecutionReward(tmp_path).score(counting, [GOLD])
    assert not [f for _, _, files in os.walk(tmp_path) for f in files]
