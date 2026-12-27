"""The language model as the latent steps need it: embeddings in, hidden states out."""
from __future__ import annotations

import copy
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence


class Backbone:
    """A causal language model of ``transformers`` (with or without LoRA) and its tokenizer."""

    def __init__(self, model: Any, tokenizer: Any):
        self.model = model
        self.tokenizer = tokenizer
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.decoder = base.base_model
        self.output = base.get_output_embeddings()
        self.embedding = base.get_input_embeddings()
        with torch.no_grad():
            #: average norm of the token embeddings
            self.norm = self.embedding.weight.float().norm(dim=-1).mean()

    @property
    def device(self) -> torch.device:
        return self.embedding.weight.device

    @property
    def width(self) -> int:
        return self.embedding.weight.shape[1]

    def rescale(self, vectors: torch.Tensor) -> torch.Tensor:
        """The vectors at the average norm of the token embeddings."""
        return torch.nn.functional.normalize(vectors.float(), dim=-1) * self.norm

    @torch.no_grad()
    def name_embedding(self, text: str) -> torch.Tensor:
        """Mean token embedding of a name, rescaled."""
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return self.rescale(self.embedding.weight[ids].float().mean(0))

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.output(hidden.to(self.output.weight.dtype)).float()

    def token_mixture(self, hidden: torch.Tensor, k: int, temperature: float) -> torch.Tensor:
        """A(z): mean embedding of the ``k`` most likely next tokens, weighted by a softmax."""
        top = self.logits(hidden).topk(k, dim=-1)
        weights = torch.softmax(top.values / temperature, dim=-1)
        return (weights.unsqueeze(-2) @ self.embedding.weight[top.indices].float()).squeeze(-2)

    def query_ids(self, sql: str) -> list[int]:
        """A query as the decoder has to produce it."""
        return self.tokenizer(sql.strip(), add_special_tokens=False)["input_ids"] + [self.tokenizer.eos_token_id]

    def embed_padded(self, rows: list[list[int]], side: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Embeddings and mask of token sequences, padded on one side."""
        ids = [torch.tensor(row, device=self.device) for row in rows]
        mask = pad_sequence([torch.ones_like(row) for row in ids], batch_first=True, padding_side=side)
        padded = pad_sequence(ids, batch_first=True, padding_side=side)
        return self.embedding(padded), mask


class CachedSequence:
    """A batch of sequences that grows chunk by chunk. Keys and values are kept, with gradients."""

    def __init__(self, backbone: Backbone):
        self._backbone = backbone
        self._cache = None
        self._mask = torch.zeros((0, 0), dtype=torch.long, device=backbone.device)

    def append(self, embeddings: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Read a chunk and return the hidden states of its positions. ``mask`` is 0 at padding."""
        if mask is None:
            mask = torch.ones(embeddings.shape[:2], dtype=torch.long, device=embeddings.device)
        length = self._mask.sum(1, keepdim=True) if self._cache is not None else 0
        self._mask = torch.cat([self._mask, mask], 1) if self._cache is not None else mask
        output = self._backbone.decoder(
            inputs_embeds=embeddings.to(self._backbone.embedding.weight.dtype),
            attention_mask=self._mask,
            position_ids=(length + mask.cumsum(1) - 1).clamp(min=0),
            past_key_values=self._cache,
            use_cache=True)
        self._cache = output.past_key_values
        return output.last_hidden_state

    def fork(self, repeat: int = 1) -> CachedSequence:
        """A copy that can grow on its own, with every row repeated ``repeat`` times."""
        new = copy.copy(self)
        new._cache = copy.copy(self._cache)
        new._cache.layers = [copy.copy(layer) for layer in self._cache.layers]
        if repeat > 1:
            new._mask = self._mask.repeat_interleave(repeat, 0)
            for layer in new._cache.layers:
                layer.keys = layer.keys.repeat_interleave(repeat, 0)
                layer.values = layer.values.repeat_interleave(repeat, 0)
        return new
