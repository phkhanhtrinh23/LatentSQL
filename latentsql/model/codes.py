"""Codes: the operators and schema items that a latent step selects from.

Each code has a key, which the latent state is compared with, and a value, which is passed on to the
next step. Both start from the embedding of the code's name. For a schema item, a learned projection
of the prompt's hidden state at the end of the item's line is added.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.functional import normalize

from ..config import PlanConfig
from ..plan.bindings import vocabulary
from ..plan import OPERATORS, Step
from ..text2sql.schema import Schema
from .backbone import Backbone


@dataclass(frozen=True)
class Codebook:
    """Codes of one question: the operators, followed by the schema items of its database."""

    items: tuple[str, ...]
    keys: torch.Tensor
    values: torch.Tensor
    operators: tuple[str, ...] = OPERATORS

    def mask(self, step: Step) -> torch.Tensor:
        chosen = torch.zeros(len(self.keys), dtype=torch.bool, device=self.keys.device)
        chosen[[self.operators.index(o) for o in step.operators]] = True
        chosen[[len(self.operators) + self.items.index(i) for i in step.items]] = True
        return chosen

    def step(self, chosen: torch.Tensor) -> Step:
        indices = chosen.nonzero().flatten().tolist()
        n = len(self.operators)
        return Step(tuple(self.operators[i] for i in indices if i < n), tuple(self.items[i - n] for i in indices if i >= n))

    def mean_value(self, chosen: torch.Tensor) -> torch.Tensor:
        """a_t: the next input is the mean value of the chosen codes."""
        return self.values[chosen].mean(0)


class CodeSelector(nn.Module):
    """The learned parameters of the codes and of their scores. All matrices and offsets start at
    zero, so selection first follows the overlap between predicted tokens and code names."""

    def __init__(self, backbone: Backbone, config: PlanConfig):
        super().__init__()
        self._backbone = backbone
        self.config = config
        self.operators = vocabulary(config.scopes, config.relations)
        d = backbone.width
        self.state_projection = nn.Parameter(torch.zeros(d, d))
        self.key_projection = nn.Parameter(torch.zeros(d, d))
        self.value_projection = nn.Parameter(torch.zeros(d, d))
        self.operator_offsets = nn.Parameter(torch.zeros(len(self.operators), d))
        self.stop_offset = nn.Parameter(torch.zeros(d))
        self.log_scale = nn.Parameter(torch.tensor(math.log(config.initial_scale)))
        self.bias = nn.Parameter(torch.tensor(float(config.initial_bias)))
        #: embeddings of the two special tokens that open the plan and the query
        self.plan_token = nn.Parameter(backbone.name_embedding("plan").cpu().clone())
        self.query_token = nn.Parameter(backbone.name_embedding("SQL").cpu().clone())
        self.register_buffer("operator_names", torch.stack([backbone.name_embedding(" " + o) for o in self.operators]).cpu(),
                             persistent=False)
        self.register_buffer("stop_name", backbone.name_embedding(" STOP").cpu(), persistent=False)
        self._item_names: dict[Schema, torch.Tensor] = {}
        self.to(backbone.device)

    def codebook(self, schema: Schema, item_states: torch.Tensor) -> Codebook:
        """``item_states``: the prompt's hidden state at the end of the line of each schema item."""
        names, context = self._names(schema), self._backbone.rescale(item_states)
        operators = self.operator_names + self.operator_offsets
        keys = torch.cat([operators, names + context @ self.key_projection])
        values = torch.cat([operators, names + context @ self.value_projection])
        return Codebook(tuple(schema.items), normalize(keys, dim=-1), values, self.operators)

    def scores(self, state: torch.Tensor, codebook: Codebook) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores of the stop decision and of all codes, for one latent state."""
        mixture = self._backbone.token_mixture(state, self.config.mixture_tokens, self.config.mixture_temperature)
        query = normalize(mixture + state.float() @ self.state_projection, dim=-1)
        stop_key = normalize(self.stop_name + self.stop_offset, dim=-1)
        scale = self.log_scale.exp()
        return scale * (stop_key @ query) + self.bias, scale * (codebook.keys @ query) + self.bias

    def _names(self, schema: Schema) -> torch.Tensor:
        if schema not in self._item_names:
            self._item_names[schema] = torch.stack([self._backbone.name_embedding(i) for i in schema.items])
        return self._item_names[schema]
