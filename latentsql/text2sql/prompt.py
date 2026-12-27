"""The model input: schema, retrieved values, external knowledge and question."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .example import Example
from .schema import Schema, load_schema, render_schema

SYSTEM = ("You are a Text2SQL model. Given a database schema, retrieved database values, optional "
          "external knowledge and a question, write one SQLite query that answers the question.")
_BEFORE_SCHEMA = "The target dialect is SQLite.\n\nDatabase schema:\n"


@dataclass(frozen=True)
class Prompt:
    schema: Schema
    system: str
    user: str
    #: schema item -> position in ``user`` of the last character of its line
    item_ends: dict[str, int]


def build_prompt(example: Example, values: Sequence[str] = ()) -> Prompt:
    """The prompt of a question. ``values`` come from ``values.retrieve_values``."""
    schema = load_schema(example.database)
    rendered = render_schema(schema)
    user = _BEFORE_SCHEMA + rendered.text + "\n"
    if values:
        user += "\nRetrieved values:\n" + "".join(f"- {v}\n" for v in values)
    if example.knowledge.strip():
        user += f"\nExternal knowledge: {example.knowledge.strip()}\n"
    user += f"\nQuestion: {example.question.strip()}"
    ends = {item: end + len(_BEFORE_SCHEMA) for item, end in rendered.ends.items()}
    return Prompt(schema, SYSTEM, user, ends)
