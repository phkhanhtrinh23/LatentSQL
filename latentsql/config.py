"""Hyperparameters. The defaults are those of the paper."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PlanConfig:
    """Latent plan and its codes."""

    #: maximum number of latent steps, K
    max_steps: int = 8
    #: weight of the plan in the training objective, lambda
    plan_weight: float = 0.1
    #: tokens in the mixture A(z), and its softmax temperature
    mixture_tokens: int = 10
    mixture_temperature: float = 0.5
    #: initial scale gamma and bias b of the scores
    initial_scale: float = 10.0
    initial_bias: float = -5.0
    scopes: bool = True
    relations: bool = True


@dataclass(frozen=True)
class LoraSettings:
    rank: int = 32
    alpha: int = 64
    dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class RetrievalConfig:
    """Database values retrieved for the prompt."""

    hash_functions: int = 64
    bands: int = 16
    values_per_keyword: int = 5
    values_per_question: int = 10
    min_similarity: float = 0.72
    max_values_per_column: int = 5000


@dataclass(frozen=True)
class SupervisedConfig:
    """First training stage: gold plans and gold queries."""

    epochs: int = 4
    #: learning rate of the LoRA adapters in the first and in the second half of the epochs
    learning_rate: float = 5e-5
    late_learning_rate: float = 1e-5
    #: learning rate of the codes and scores
    head_learning_rate: float = 1e-3
    batch_size: int = 16
    max_grad_norm: float = 1.0
    #: longer examples (prompt, plan and query) are left out
    max_example_tokens: int = 4096
    #: a batch is split so that one forward pass has at most this many padded tokens (memory only)
    max_tokens_per_pass: int = 4096
    seed: int = 0


@dataclass(frozen=True)
class RLConfig:
    """Second training stage: sampled plans and queries."""

    questions: int = 1000
    visits: int = 2
    #: samples per question, G
    group_size: int = 8
    learning_rate: float = 1e-6
    #: learning rate of the codes and scores
    head_learning_rate: float = 2e-5
    clip_range: float = 0.2
    max_query_tokens: int = 256
    #: questions per update, and updates on the same samples
    batch_questions: int = 8
    updates_per_batch: int = 1
    max_grad_norm: float = 1.0
    seed: int = 0


@dataclass(frozen=True)
class RewardConfig:
    """Database instances and the counterexample search."""

    initial_instances: int = 5
    max_instances: int = 20
    #: seconds per query execution
    execution_timeout: float = 30.0
    #: larger databases get no edited copies, only counterexamples
    max_database_bytes: int = 512 * 2**20
    seed: int = 0
