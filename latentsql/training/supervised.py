"""First stage: learn the gold plan and the gold query together."""
from __future__ import annotations

import logging
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch

from ..config import RetrievalConfig, SupervisedConfig
from ..model import LatentSQL
from ..plan import Plan, compile_plan
from ..text2sql.example import Example
from ..text2sql.execution import execute
from ..text2sql.prompt import Prompt, build_prompt
from ..text2sql.values import retrieve_values

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Record:
    example: Example
    prompt: Prompt
    plan: Plan
    query: list[int]
    #: positions of the prompt, the plan and the query
    length: int


def build_records(model: LatentSQL, examples: Iterable[Example], config: SupervisedConfig = SupervisedConfig(),
                  retrieval: RetrievalConfig = RetrievalConfig()) -> list[Record]:
    """Training records of the examples whose gold query runs, has a plan, and fits in the length limit."""
    records = []
    for example in examples:
        if not execute(example.database, example.gold_sql).ok:
            continue
        prompt = build_prompt(example, retrieve_values(example, retrieval))
        plan = compile_plan(example.gold_sql, prompt.schema, model.config.max_steps,
                            scopes=model.config.scopes, relations=model.config.relations)
        query = model.backbone.query_ids(example.gold_sql)
        length = len(model.encode(prompt)[0]) + len(plan) + 2 + len(query)
        if plan and length <= config.max_example_tokens:
            records.append(Record(example, prompt, plan, query, length))
    return records


def supervised_loss(model: LatentSQL, records: Sequence[Record]) -> torch.Tensor:
    """Sum over the records of -log p(Y* | x, a*) / N - lambda log p(tau* | x) / (T + 1)."""
    log_probs = model.log_probs(model.read([r.prompt for r in records]), [r.plan for r in records],
                                [r.query for r in records])
    n_tokens = torch.tensor([len(r.query) for r in records], device=log_probs.query.device)
    n_decisions = torch.tensor([len(r.plan) + 1 for r in records], device=log_probs.plan.device)
    return -(log_probs.query.sum(1) / n_tokens
             + model.config.plan_weight * log_probs.plan.sum(1) / n_decisions).sum()


def train_supervised(model: LatentSQL, records: Sequence[Record],
                     config: SupervisedConfig = SupervisedConfig()) -> list[float]:
    """Train the adapters and the codes in place. Returns the mean loss of each epoch."""
    if not records:
        raise ValueError("there are no training records")
    rng = random.Random(config.seed)
    torch.manual_seed(config.seed)
    adapters, codes = model.adapter_parameters(), list(model.selector.parameters())
    optimizer = torch.optim.AdamW([{"params": adapters}, {"params": codes, "lr": config.head_learning_rate}])
    model.model.train()
    losses = []
    for epoch in range(config.epochs):
        late = epoch >= config.epochs / 2
        optimizer.param_groups[0]["lr"] = config.late_learning_rate if late else config.learning_rate
        total = 0.0
        shuffled = rng.sample(list(records), len(records))
        for start in range(0, len(shuffled), config.batch_size):
            batch = shuffled[start:start + config.batch_size]
            for part in _split(batch, config.max_tokens_per_pass):
                loss = supervised_loss(model, part)
                (loss / len(batch)).backward()
                total += loss.item()
            for group in (adapters, codes):
                torch.nn.utils.clip_grad_norm_(group, config.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
        losses.append(total / len(records))
        logger.info("epoch %d of %d: loss %.4f", epoch + 1, config.epochs, losses[-1])
    model.model.eval()
    return losses


def _split(batch: Sequence[Record], max_tokens: int) -> list[list[Record]]:
    """Parts of similar length, each with at most ``max_tokens`` padded tokens where possible."""
    parts: list[list[Record]] = []
    for record in sorted(batch, key=lambda r: r.length):
        if parts and record.length * (len(parts[-1]) + 1) <= max_tokens:
            parts[-1].append(record)
        else:
            parts.append([record])
    return parts
