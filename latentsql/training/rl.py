"""Second stage: reinforcement learning on sampled plans and queries (Dr. GRPO).

Every plan has a probability, so the reward of a query also trains the latent steps. The gold plan is
not used here: any plan that leads to a correct query is rewarded.
"""
from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

from ..config import RLConfig
from ..model import Generation, LatentSQL
from ..model.latent import LogProbs
from ..text2sql.example import Example
from .supervised import Record

logger = logging.getLogger(__name__)


class Reward(Protocol):
    def score(self, example: Example, queries: Sequence[str]) -> list[float]:
        """The rewards of a group of queries for one question."""


@dataclass(frozen=True)
class Group:
    """The samples of one question."""

    record: Record
    samples: list[Generation]
    rewards: list[float]

    @property
    def advantages(self) -> list[float]:
        mean = sum(self.rewards) / len(self.rewards)
        return [reward - mean for reward in self.rewards]


def clipped_loss(new: LogProbs, old: LogProbs, advantages: torch.Tensor, clip_range: float) -> torch.Tensor:
    """The clipped surrogate, summed over all decisions. A plan step, the decision to stop and a token of
    the query are one decision each. As in Dr. GRPO, the sum is not divided by the length of a sample."""
    total = advantages.new_zeros(())
    for new_part, old_part in ((new.plan, old.plan), (new.query, old.query)):
        ratio = torch.exp(new_part - old_part)
        weight = advantages[:, None]
        surrogate = torch.minimum(ratio * weight, ratio.clamp(1 - clip_range, 1 + clip_range) * weight)
        # padding has a ratio of one and no gradient
        total = total - surrogate.sum()
    return total


def sample_group(model: LatentSQL, record: Record, reward: Reward, config: RLConfig) -> Group:
    """Sample plans, and one query after each, and compute their rewards."""
    with torch.no_grad():
        context = model.read([record.prompt]).repeat(config.group_size)
    samples = model.generate(context, config.max_query_tokens, sample=True)
    return Group(record, samples, reward.score(record.example, [s.sql for s in samples]))


def train_rl(model: LatentSQL, records: Sequence[Record], reward: Reward, config: RLConfig = RLConfig()) -> list[float]:
    """Train the adapters and the codes in place, on ``config.questions`` randomly chosen records (see
    ``build_records``). Returns the mean reward of each update batch."""
    if not records:
        raise ValueError("there are no training records")
    rng = random.Random(config.seed)
    torch.manual_seed(config.seed)
    chosen = rng.sample(list(records), min(config.questions, len(records)))
    adapters, codes = model.adapter_parameters(), list(model.selector.parameters())
    optimizer = torch.optim.AdamW([{"params": adapters, "lr": config.learning_rate},
                                   {"params": codes, "lr": config.head_learning_rate}])
    model.model.eval()                    # without dropout, updates use the probabilities of the samples
    history = []
    for _ in range(config.visits):
        shuffled = rng.sample(chosen, len(chosen))
        for start in range(0, len(shuffled), config.batch_questions):
            groups = [sample_group(model, record, reward, config)
                      for record in shuffled[start:start + config.batch_questions]]
            _update(model, groups, optimizer, config)
            rewards = [r for group in groups for r in group.rewards]
            history.append(sum(rewards) / len(rewards))
            logger.info("update %d: mean reward %.3f", len(history), history[-1])
    return history


def _update(model: LatentSQL, groups: Sequence[Group], optimizer: torch.optim.Optimizer, config: RLConfig) -> None:
    groups = [group for group in groups if max(group.rewards) - min(group.rewards) > 1e-6]
    if not groups:
        return
    old: dict[int, LogProbs] = {}
    scale = config.group_size * config.max_query_tokens * config.batch_questions
    for _ in range(config.updates_per_batch):
        for i, group in enumerate(groups):
            context = model.read([group.record.prompt]).repeat(len(group.samples))
            new = model.log_probs(context, [s.plan for s in group.samples], [s.query_ids for s in group.samples])
            old.setdefault(i, LogProbs(new.plan.detach(), new.query.detach()))
            advantages = torch.tensor(group.advantages, device=new.query.device)
            (clipped_loss(new, old[i], advantages, config.clip_range) / scale).backward()
        for parameters in optimizer.param_groups:
            torch.nn.utils.clip_grad_norm_(parameters["params"], config.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()
