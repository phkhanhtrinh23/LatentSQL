"""The verifier client, tested with a small stand-in for the VeriEQL source folder."""
import sqlite3
import sys

import pytest

from latentsql import VeriEQL
from latentsql.text2sql.execution import execute

ENVIRONMENT = '''
import time

class Environment:
    def __init__(self, **kwargs): self.tables = {}
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def create_database(self, attributes, bound_size, name): self.tables[name] = attributes
    def add_constraints(self, constraints): self.constraints = constraints
    def save_checkpoints(self): pass
    def analyze(self, gold, predicted):
        print("noise on standard output")
        if "sleep" in predicted: time.sleep(60)
        if "unsupported" in predicted: raise NotImplementedError(predicted)
        self.counterexample_dict = {"CITY": [{"CITY_ID": "1", "NAME": "'LAKEWOOD'", "POPULATION": "NULL"}]}
        return "same" in predicted
'''
GOLD = "SELECT COUNT(*) FROM city WHERE name = 'Lakewood'"


@pytest.fixture
def verifier(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "constants.py").write_text("class DIALECT:\n    ALL = 'all'\n")
    (source / "environment.py").write_text(ENVIRONMENT)
    client = VeriEQL(sys.executable, str(source), timeout=1.0)
    yield client
    client.close()


def test_counterexample_is_written_and_checked(verifier, database, tmp_path):
    path = str(tmp_path / "found.sqlite")
    assert verifier.search(database, "SELECT COUNT(population) FROM city WHERE name = 'Lakewood'", GOLD, path)
    assert execute(path, "SELECT * FROM city").rows == ((1, "Lakewood", None),)


@pytest.mark.parametrize("predicted", [
    "SELECT COUNT(city_id) FROM city WHERE name = 'Lakewood'",      # the claimed counterexample is none
    "SELECT COUNT(*) AS same FROM city",
    "SELECT unsupported FROM city",
])
def test_no_counterexample(predicted, verifier, database, tmp_path):
    path = tmp_path / "none.sqlite"
    assert not verifier.search(database, predicted, GOLD, str(path))
    assert not path.exists()


def test_timeout_replaces_the_process(verifier, database, tmp_path):
    path = str(tmp_path / "found.sqlite")
    assert not verifier.search(database, "SELECT sleep FROM city", GOLD, path)
    assert verifier.search(database, "SELECT COUNT(population) FROM city WHERE name = 'Lakewood'", GOLD, path)


def test_counterexample_respects_unique_indexes(verifier, tmp_path):
    database, path = str(tmp_path / "unique.sqlite"), str(tmp_path / "found.sqlite")
    with sqlite3.connect(database) as conn:
        conn.executescript("CREATE TABLE city (city_id INT, name TEXT, population INT);"
                           "CREATE UNIQUE INDEX one_name ON city (name);")
    assert verifier.search(database, "SELECT COUNT(population) FROM city", "SELECT COUNT(*) FROM city", path)
    with sqlite3.connect(path) as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO city VALUES (2, 'LAKEWOOD', 0)")


def test_broken_installation_is_reported(tmp_path, database):
    (tmp_path / "constants.py").write_text("class DIALECT:\n    ALL = 'all'\n")
    (tmp_path / "environment.py").write_text("class Environment:\n"
                                             "    def __init__(self, **kwargs): raise TypeError('wrong z3')\n")
    with pytest.raises(RuntimeError, match="wrong z3"):
        VeriEQL(sys.executable, str(tmp_path)).search(database, "SELECT 1 FROM city", GOLD, str(tmp_path / "x.sqlite"))
