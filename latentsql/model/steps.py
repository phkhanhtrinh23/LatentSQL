"""The probability of a plan step: a non-empty set of codes.

Every code is an independent yes-or-no decision, and the empty set is excluded, so the probabilities
of all other sets add up to one. The stop decision comes before each step except the first, and the
model must stop after K steps. With it, whole plans form a distribution as well.
"""
from __future__ import annotations

import torch
from torch.nn.functional import logsigmoid


def step_log_prob(scores: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
    """log p(tau | z) for the scores of all codes and the boolean mask of the chosen ones."""
    return torch.where(chosen, logsigmoid(scores), logsigmoid(-scores)).sum() - _first_choice(scores).logsumexp(0)


def _first_choice(scores: torch.Tensor) -> torch.Tensor:
    """For each code, the log-probability that it is the first one chosen. Together they give the
    probability of a non-empty set, without loss of precision when it is very small."""
    log_none = logsigmoid(-scores)
    return logsigmoid(scores) + log_none.cumsum(0) - log_none


def stop_log_prob(stop_score: torch.Tensor, stops: bool, step: int, max_steps: int) -> torch.Tensor:
    """Log-probability of stopping, or of going on, before step number ``step`` (from 0)."""
    if step == 0 or step == max_steps:
        if stops != (step == max_steps):
            raise ValueError(f"a plan has between 1 and {max_steps} steps")
        return stop_score * 0.0
    return logsigmoid(stop_score if stops else -stop_score)


def choose_step(scores: torch.Tensor) -> torch.Tensor:
    """All codes with a probability above one half, or the most likely one if there is none."""
    chosen = scores > 0
    if not chosen.any():
        chosen[scores.argmax()] = True
    return chosen


def sample_step(scores: torch.Tensor) -> torch.Tensor:
    """An exact draw from :func:`step_log_prob`. It draws the first chosen code and then every later
    one on its own, which has the same distribution as drawing again until the set is not empty."""
    first = torch.multinomial(torch.softmax(_first_choice(scores), 0), 1)
    chosen = torch.bernoulli(torch.sigmoid(scores)).bool()
    chosen[:first] = False
    chosen[first] = True
    return chosen
