"""One Text2SQL question."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    question: str
    #: path of the SQLite file
    database: str
    #: gold query; needed for training only
    gold_sql: str = ""
    #: external knowledge, as BIRD provides it
    knowledge: str = ""
    #: whose rule execution accuracy follows: "bird", "spider" or "strict"
    #: (see ``execution.execution_match``)
    match_rule: str = "strict"
