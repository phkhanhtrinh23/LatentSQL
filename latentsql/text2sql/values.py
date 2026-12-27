"""Database values that match the question, found with locality-sensitive hashing.

Every distinct text value is indexed once by MinHash signatures of its character trigrams. Word
spans of the question query the index, and the candidates are ranked by edit similarity.
"""
from __future__ import annotations

import functools
import hashlib
import re
import sqlite3
from collections import defaultdict
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from difflib import SequenceMatcher

from ..config import RetrievalConfig
from .example import Example
from .schema import connect, load_schema, quoted

MAX_VALUE_CHARS = 80
MAX_KEYWORDS = 40
MAX_CANDIDATES = 200

_STOPWORDS = frozenset("""
    a an and are as at be been before between both by can did do does each for from had has have how
    in into is it its least less list many more most name names not number of on or other show than
    that the their there these those to was were what when where which who whose with would""".split())


@dataclass(frozen=True)
class Value:
    table: str
    column: str
    text: str

    def __str__(self) -> str:
        return f"{self.table}.{self.column} = {self.text!r}"


class ValueIndex:
    """Text values of one database. A keyword that shares no hash bucket or word with any value is
    looked up by the first letters of its words, which finds misspelled values."""

    def __init__(self, config: RetrievalConfig = RetrievalConfig()):
        if config.hash_functions % config.bands:
            raise ValueError("hash_functions must be a multiple of bands")
        self.config = config
        self.values: list[Value] = []
        self._buckets: dict[tuple, list[int]] = defaultdict(list)
        self._words: dict[str, list[int]] = defaultdict(list)
        self._prefixes: dict[str, list[int]] = defaultdict(list)

    @classmethod
    def build(cls, database: str, config: RetrievalConfig = RetrievalConfig()) -> ValueIndex:
        index = cls(config)
        with closing(connect(database)) as conn:
            for table in load_schema(database).tables:
                for column in table.columns:
                    if column.is_numeric:
                        continue
                    for text in _distinct(conn, table.name, column.name, config.max_values_per_column):
                        index.add(Value(table.name, column.name, text))
        return index

    def add(self, value: Value) -> None:
        i = len(self.values)
        self.values.append(value)
        for bucket in self._bands(value.text):
            self._buckets[bucket].append(i)
        for word in _words(value.text):
            if len(word) >= 2:
                self._words[word].append(i)
                self._prefixes[word[:2]].append(i)

    def search(self, keyword: str) -> list[tuple[float, Value]]:
        """The most similar values with their similarity, best first."""
        scored = []
        for i in self._candidates(keyword):
            value = self.values[i]
            similarity = SequenceMatcher(None, keyword.lower(), value.text.lower()).ratio()
            if keyword.lower() in value.text.lower():
                similarity = max(similarity, 0.9)
            if similarity >= self.config.min_similarity:
                scored.append((similarity, value))
        scored.sort(key=lambda pair: -pair[0])
        return scored[:self.config.values_per_keyword]

    def _candidates(self, keyword: str) -> list[int]:
        found = dict.fromkeys(i for bucket in self._bands(keyword) for i in self._buckets.get(bucket, ()))
        found = dict.fromkeys(list(found)[:MAX_CANDIDATES])
        words = _words(keyword)
        for word in words:
            found.update(dict.fromkeys(self._words.get(word, ())[:MAX_CANDIDATES]))
        if not found:
            for word in words:
                found.update(dict.fromkeys(self._prefixes.get(word[:2], ())[:MAX_CANDIDATES]))
        return sorted(found)

    def _bands(self, text: str) -> list[tuple]:
        signature = _minhash(text, self.config.hash_functions)
        rows = self.config.hash_functions // self.config.bands
        return [(b, signature[b * rows:(b + 1) * rows]) for b in range(self.config.bands)]


def retrieve_values(example: Example, config: RetrievalConfig = RetrievalConfig()) -> list[str]:
    """Values for the prompt of a question, written as ``table.column = 'value'``."""
    index = _index_of(example.database, config)
    best: dict[Value, float] = {}
    for keyword in keywords(f"{example.question.strip()} {example.knowledge.strip()}".strip()):
        for similarity, value in index.search(keyword):
            best[value] = max(similarity, best.get(value, 0.0))
    ranked = sorted(best, key=lambda value: -best[value])
    return [str(value) for value in ranked[:config.values_per_question]]


@functools.lru_cache(maxsize=256)
def _index_of(database: str, config: RetrievalConfig) -> ValueIndex:
    return ValueIndex.build(database, config)


def keywords(text: str) -> list[str]:
    """Quoted strings, capitalised spans, and spans of one to four content words."""
    candidates = re.findall(r"['\"]([^'\"]{2,80})['\"]", text)
    candidates += re.findall(r"\b(?:[A-Z][\w'-]*(?:\s+|$)){1,5}", text)
    content = [word for word in re.findall(r"[A-Za-z0-9][A-Za-z0-9_'-]*", text)
               if len(word) >= 2 and word.lower() not in _STOPWORDS]
    for width in (4, 3, 2, 1):
        candidates += [" ".join(content[i:i + width]) for i in range(len(content) - width + 1)]
    unique: dict[str, str] = {}
    for candidate in candidates:
        clean = re.sub(r"\s+", " ", candidate).strip(" .,:;!?\t\r\n")
        if len(clean) >= 2:
            unique.setdefault(clean.lower(), clean)
    return list(unique.values())[:MAX_KEYWORDS]


def _distinct(conn: sqlite3.Connection, table: str, column: str, limit: int) -> Iterable[str]:
    rows = conn.execute(f"SELECT DISTINCT {quoted(column)} FROM {quoted(table)} "
                        f"WHERE {quoted(column)} IS NOT NULL LIMIT {int(limit)}")
    for (value,) in rows:
        text = str(value).strip()
        if text and len(text) <= MAX_VALUE_CHARS:
            yield text


def _words(text: str) -> list[str]:
    return sorted(set(re.findall(r"[a-z0-9]+", text.lower())))


def _minhash(text: str, n: int) -> tuple[int, ...]:
    text = re.sub(r"\s+", " ", text.strip().lower())
    trigrams = {text[i:i + 3] for i in range(max(1, len(text) - 2))}
    return tuple(min(_hash(t, seed) for t in trigrams) for seed in range(n))


def _hash(text: str, seed: int) -> int:
    digest = hashlib.blake2b(text.encode(), digest_size=8, salt=seed.to_bytes(8, "little")).digest()
    return int.from_bytes(digest[:4], "little")
