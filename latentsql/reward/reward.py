"""The reward of a sampled query: R(Y) = R_atomic(Y) + 1[EX = 1] R_spur(Y).

R_spur is 1 if the query returns the rows of the gold query on every instance in the pool. The pool
starts with edited copies of the original database. It grows when a query passes all instances although
its atomic operations differ from those of the gold query, and the verifier finds a counterexample.
"""
from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..config import RewardConfig
from ..text2sql.example import Example
from ..text2sql.execution import execute, execution_match, same_rows, sorts_result
from ..text2sql.schema import load_schema
from .atomic import atomic_operations, atomic_reward
from .instances import build_instances


class Verifier(Protocol):
    """``VeriEQL``, or any other search for a database on which two queries disagree."""

    def search(self, database: str, predicted: str, gold: str, path: str) -> bool:
        """Write such a database to ``path`` and return True, or return False."""


@dataclass
class _Pool:
    folder: Path
    initial: list[str] = field(default_factory=list)
    counterexamples: list[str] = field(default_factory=list)


class ExecutionReward:
    """Rewards for groups of sampled queries. ``folder`` keeps the instances. Without a verifier the
    pool does not grow."""

    def __init__(self, folder: str | Path, verifier: Verifier | None = None, config: RewardConfig = RewardConfig()):
        self.folder = Path(folder)
        self.verifier = verifier
        self.config = config
        self._pools: dict[tuple[str, str], _Pool] = {}

    def score(self, example: Example, queries: Sequence[str]) -> list[float]:
        """The rewards of a group of queries for one question. All of them are tested on the same final
        pool, so their order does not matter."""
        pool = self._open_pool(example)
        try:
            passing = [sql for sql in dict.fromkeys(queries) if self._is_correct(example, sql)
                       and self._passes(example, sql, pool.initial + pool.counterexamples)]
            for sql in passing:
                self._challenge(example, sql, pool)
            robust = {sql for sql in passing if self._passes(example, sql, pool.counterexamples)}
        finally:
            _delete_initial_instances(pool)
        schema = load_schema(example.database)
        return [atomic_reward(sql, example.gold_sql, schema) + float(sql in robust) for sql in queries]

    def _is_correct(self, example: Example, sql: str) -> bool:
        return execution_match(sql, example.gold_sql, example.database, example.match_rule,
                               self.config.execution_timeout)

    def _passes(self, example: Example, sql: str, instances: Sequence[str]) -> bool:
        ordered = sorts_result(example.gold_sql)
        for instance in instances:
            expected = execute(instance, example.gold_sql, self.config.execution_timeout)
            if expected.ok and not same_rows(execute(instance, sql, self.config.execution_timeout), expected, ordered):
                return False
        return True

    def _challenge(self, example: Example, sql: str, pool: _Pool) -> None:
        """Search for a counterexample to a suspicious query, and add it to the pool."""
        schema = load_schema(example.database)
        if (self.verifier is None
                or len(pool.initial) + len(pool.counterexamples) >= self.config.max_instances
                or atomic_operations(sql, schema) == atomic_operations(example.gold_sql, schema)
                or not self._passes(example, sql, pool.counterexamples)):
            return
        path = str(pool.folder / f"counterexample_{len(pool.counterexamples)}.sqlite")
        if self.verifier.search(example.database, sql, example.gold_sql, path):
            pool.counterexamples.append(path)

    def _open_pool(self, example: Example) -> _Pool:
        key = (os.path.abspath(example.database), example.gold_sql)
        if key not in self._pools:
            name = hashlib.sha256("\0".join(key).encode()).hexdigest()[:20]
            self._pools[key] = _Pool(self.folder / name)
        pool = self._pools[key]
        pool.folder.mkdir(parents=True, exist_ok=True)
        if os.path.getsize(example.database) <= self.config.max_database_bytes:
            pool.initial = build_instances(example.database, example.gold_sql, pool.folder,
                                           self.config.initial_instances, self.config.seed,
                                           self.config.execution_timeout)
        return pool


def _delete_initial_instances(pool: _Pool) -> None:
    """They are full copies of the database, and the next visit builds the same ones again.
    Counterexamples are small and stay."""
    for path in pool.initial:
        os.remove(path)
