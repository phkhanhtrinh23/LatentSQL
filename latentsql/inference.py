"""Answer a question with one query, or by a vote over several samples."""
from __future__ import annotations

from collections import Counter

import torch

from .config import RetrievalConfig
from .model import Generation, LatentSQL
from .model.latent import Context
from .text2sql.example import Example
from .text2sql.execution import execute
from .text2sql.prompt import build_prompt
from .text2sql.values import retrieve_values


def predict(model: LatentSQL, example: Example, retrieval: RetrievalConfig = RetrievalConfig()) -> Generation:
    """The most likely plan, step by step, and the greedy query after it."""
    return model.generate(_read(model, example, retrieval))[0]


def predict_by_vote(model: LatentSQL, example: Example, votes: int = 30, timeout: float = 30.0,
                    retrieval: RetrievalConfig = RetrievalConfig()) -> Generation:
    """Read the prompt once, sample ``votes`` plans and queries at temperature 1, and return the first
    query with the most frequent result. Queries that fail do not vote. The order of the rows is ignored,
    because it is not known whether the question asks for one."""
    samples = model.generate(_read(model, example, retrieval).repeat(votes), sample=True)
    executed = {sql: execute(example.database, sql, timeout) for sql in {s.sql for s in samples}}
    results = {sql: frozenset(Counter(r.rows).items()) for sql, r in executed.items() if r.ok}
    if not results:
        return samples[0]
    winner, _ = Counter(results[s.sql] for s in samples if s.sql in results).most_common(1)[0]
    return next(s for s in samples if results.get(s.sql) == winner)


@torch.no_grad()
def _read(model: LatentSQL, example: Example, retrieval: RetrievalConfig) -> Context:
    model.model.eval()
    return model.read([build_prompt(example, retrieve_values(example, retrieval))])
