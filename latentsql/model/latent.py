"""LatentSQL: a language model that selects a latent plan before it writes the query.

    prompt <plan> a_1 ... a_T <sql> query

The state after ``<plan>`` selects the first step, and the state after a_t the next one. The input
a_t is the mean value of the codes in step t.
"""
from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from ..config import LoraSettings, PlanConfig
from ..plan import Plan
from ..text2sql.prompt import Prompt
from .backbone import Backbone, CachedSequence
from .codes import Codebook, CodeSelector
from .steps import choose_step, sample_step, step_log_prob, stop_log_prob

_SELECTOR_FILE = "code_selector.pt"


@dataclass(frozen=True)
class Context:
    """Prompts that have been read, up to and including ``<plan>``."""

    sequence: CachedSequence
    #: the first latent state of each row
    state: torch.Tensor
    codebooks: list[Codebook]

    def repeat(self, n: int) -> Context:
        """Every row ``n`` times, for several samples per question."""
        return Context(self.sequence.fork(n), self.state.repeat_interleave(n, 0),
                       [codebook for codebook in self.codebooks for _ in range(n)])


@dataclass(frozen=True)
class LogProbs:
    """Log-probabilities of given plans and queries, padded with zeros."""

    #: (rows, steps + 1): each step with the decision to go on, and then the decision to stop
    plan: torch.Tensor
    #: (rows, tokens)
    query: torch.Tensor


@dataclass(frozen=True)
class Generation:
    plan: Plan
    query_ids: list[int]
    sql: str


class LatentSQL:
    """The backbone together with the codes. Use :meth:`from_pretrained` or :meth:`load`."""

    def __init__(self, model: Any, tokenizer: Any, config: PlanConfig = PlanConfig()):
        if tokenizer.eos_token_id is None:
            raise ValueError("the tokenizer needs an end-of-sequence token")
        self.config = config
        self.model = model
        self.backbone = Backbone(model, tokenizer)
        self.selector = CodeSelector(self.backbone, config)

    # construction and storage

    @classmethod
    def from_pretrained(cls, name: str, config: PlanConfig = PlanConfig(), lora: LoraSettings = LoraSettings(),
                        device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> LatentSQL:
        """A pretrained language model with new LoRA adapters and new codes."""
        from peft import LoraConfig, get_peft_model

        model, tokenizer = _load_backbone(name, device, dtype)
        adapters = LoraConfig(r=lora.rank, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
                              target_modules=list(lora.target_modules), task_type="CAUSAL_LM")
        return cls(get_peft_model(model, adapters), tokenizer, config)

    @classmethod
    def load(cls, folder: str | Path, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> LatentSQL:
        """A model that :meth:`save` has written. It can be trained further."""
        from peft import PeftConfig, PeftModel

        stored = torch.load(Path(folder) / _SELECTOR_FILE, map_location="cpu", weights_only=True)
        base = PeftConfig.from_pretrained(str(folder)).base_model_name_or_path
        model, tokenizer = _load_backbone(base, device, dtype)
        # Checkpoints predating both code families used only base operators.
        config = {"scopes": False, "relations": False, **stored["config"]}
        latent = cls(PeftModel.from_pretrained(model, str(folder), is_trainable=True), tokenizer,
                     PlanConfig(**config))
        latent.selector.load_state_dict(stored["parameters"])
        return latent

    def save(self, folder: str | Path) -> None:
        """Write the LoRA adapters and the codes. The backbone itself is not stored."""
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(folder))
        torch.save({"config": asdict(self.config), "parameters": self.selector.state_dict()},
                   Path(folder) / _SELECTOR_FILE)

    def adapter_parameters(self) -> list[torch.nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    # passes

    def encode(self, prompt: Prompt) -> tuple[list[int], list[int]]:
        """Token ids of a prompt, and the index of the last token of each schema item's line."""
        tokenizer = self.backbone.tokenizer
        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": prompt.system}, {"role": "user", "content": prompt.user}],
            tokenize=False, add_generation_prompt=True)
        start = text.find(prompt.user)
        if start < 0:
            raise ValueError("the chat template of the tokenizer changes the user message")
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        token_ends = torch.tensor([end for _, end in encoded["offset_mapping"]])
        line_ends = torch.tensor([start + prompt.item_ends[item] + 1 for item in prompt.schema.items])
        return encoded["input_ids"], torch.searchsorted(token_ends, line_ends).tolist()

    def read(self, prompts: Sequence[Prompt]) -> Context:
        """Read a batch of prompts and compute the keys and values of their codes."""
        rows, item_tokens = zip(*(self.encode(prompt) for prompt in prompts))
        embeddings, mask = self.backbone.embed_padded(list(rows), side="left")
        embeddings = torch.cat([embeddings, self._token(self.selector.plan_token, len(rows))], 1)
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        sequence = CachedSequence(self.backbone)
        with self._autocast():
            hidden = sequence.append(embeddings, mask)
        padding = [mask.shape[1] - 1 - len(row) for row in rows]
        codebooks = [
            self.selector.codebook(prompt.schema, hidden[b, torch.tensor(tokens, device=hidden.device) + padding[b]])
            for b, (prompt, tokens) in enumerate(zip(prompts, item_tokens))]
        return Context(sequence, hidden[:, -1], codebooks)

    def log_probs(self, context: Context, plans: Sequence[Plan], queries: Sequence[list[int]]) -> LogProbs:
        """Exact log-probabilities of the given plans and queries. All inputs are known in advance, so
        the plan and the query are processed in one pass."""
        chosen = [[codebook.mask(step) for step in plan] for codebook, plan in zip(context.codebooks, plans)]
        rows = []
        for codebook, steps, query in zip(context.codebooks, chosen, queries):
            inputs = [codebook.mean_value(step)[None] for step in steps] + [self.selector.query_token[None]]
            tokens = torch.tensor(query[:-1], dtype=torch.long, device=self.backbone.device)
            rows.append(torch.cat([*inputs, self.backbone.embedding(tokens).float()]))
        mask = pad_sequence([torch.ones(len(row), dtype=torch.long, device=self.backbone.device) for row in rows],
                            batch_first=True)
        with self._autocast():
            hidden = context.sequence.fork().append(pad_sequence(rows, batch_first=True), mask)
        return LogProbs(
            pad_sequence([self._plan_log_probs(torch.cat([context.state[b, None], hidden[b, :len(steps)]]), steps,
                                               context.codebooks[b])
                          for b, steps in enumerate(chosen)], batch_first=True),
            pad_sequence([self._query_log_probs(hidden[b, len(plans[b]):len(plans[b]) + len(query)], query)
                          for b, query in enumerate(queries)], batch_first=True))

    def _plan_log_probs(self, states: torch.Tensor, steps: list[torch.Tensor], codebook: Codebook) -> torch.Tensor:
        terms = []
        for t, state in enumerate(states):
            stop_score, scores = self.selector.scores(state, codebook)
            stops = t == len(steps)
            term = stop_log_prob(stop_score, stops, t, self.config.max_steps)
            terms.append(term if stops else term + step_log_prob(scores, steps[t]))
        return torch.stack(terms)

    def _query_log_probs(self, states: torch.Tensor, query: list[int]) -> torch.Tensor:
        targets = torch.tensor(query, device=states.device)
        return torch.log_softmax(self.backbone.logits(states), -1).gather(-1, targets[:, None])[:, 0]

    # generation

    @torch.no_grad()
    def generate(self, context: Context, max_query_tokens: int = 512, sample: bool = False) -> list[Generation]:
        """One plan and one query per row: the most likely decisions, or samples at temperature 1."""
        sequence = context.sequence.fork()
        plans = self._generate_plans(context, sequence, sample)
        queries = self._generate_queries(sequence, len(plans), max_query_tokens, sample)
        decode = self.backbone.tokenizer.decode
        return [Generation(plan, ids, decode(ids, skip_special_tokens=True).strip())
                for plan, ids in zip(plans, queries)]

    def _generate_plans(self, context: Context, sequence: CachedSequence, sample: bool) -> list[Plan]:
        states, codebooks = context.state, context.codebooks
        plans: list[Plan] = [() for _ in codebooks]
        planning = torch.ones(len(plans), 1, dtype=torch.long, device=states.device)
        for t in range(self.config.max_steps):
            inputs = torch.zeros(len(plans), 1, self.backbone.width, device=states.device)
            for b in planning.flatten().nonzero().flatten().tolist():
                stop_score, scores = self.selector.scores(states[b], codebooks[b])
                threshold = torch.rand((), device=states.device) if sample else 0.5
                if t > 0 and torch.sigmoid(stop_score) > threshold:
                    planning[b] = 0
                    continue
                chosen = sample_step(scores) if sample else choose_step(scores)
                plans[b] = (*plans[b], codebooks[b].step(chosen))
                inputs[b, 0] = codebooks[b].mean_value(chosen)
            if not planning.any():
                break
            with self._autocast():
                states = torch.where(planning.bool(), sequence.append(inputs, planning)[:, -1], states)
        return plans

    def _generate_queries(self, sequence: CachedSequence, n: int, max_tokens: int, sample: bool) -> list[list[int]]:
        end = self.backbone.tokenizer.eos_token_id
        queries: list[list[int]] = [[] for _ in range(n)]
        writing = torch.ones(n, 1, dtype=torch.long, device=self.backbone.device)
        inputs = self._token(self.selector.query_token, n)
        for _ in range(max_tokens):
            with self._autocast():
                hidden = sequence.append(inputs, writing)
            logits = self.backbone.logits(hidden[:, -1])
            tokens = torch.multinomial(torch.softmax(logits, -1), 1) if sample else logits.argmax(-1, keepdim=True)
            for b in writing.flatten().nonzero().flatten().tolist():
                queries[b].append(int(tokens[b]))
            writing = writing * (tokens != end)
            if not writing.any():
                break
            inputs = self.backbone.embedding(tokens)
        return queries

    def _token(self, vector: torch.Tensor, rows: int) -> torch.Tensor:
        return vector.to(self.backbone.embedding.weight.dtype).expand(rows, 1, -1)

    def _autocast(self) -> contextlib.AbstractContextManager:
        dtype = self.backbone.embedding.weight.dtype
        if dtype == torch.float32:
            return contextlib.nullcontext()
        return torch.autocast(self.backbone.device.type, dtype=dtype)


def _load_backbone(name: str, device: str, dtype: torch.dtype) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device), AutoTokenizer.from_pretrained(name)
