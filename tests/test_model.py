import pytest
import torch
from transformers import LlamaForCausalLM

from latentsql import Example, LatentSQL, LoraSettings, Step, compile_plan, predict, predict_by_vote
from latentsql.text2sql.prompt import build_prompt
from latentsql.text2sql.schema import load_schema

pytest_plugins = ["tests.fixtures"]


@pytest.fixture
def batch(example, database):
    """Two questions with prompts, plans and queries of different lengths."""
    sqls = [example.gold_sql, "SELECT name FROM city"]
    prompts = [build_prompt(example), build_prompt(Example("All cities?", database), ["city.name = 'Lakewood'"])]
    return prompts, [compile_plan(sql, load_schema(database)) for sql in sqls], sqls


def test_item_tokens_are_the_ends_of_lines(model, example):
    prompt = build_prompt(example)
    ids, tokens = model.encode(prompt)
    for item, token in zip(prompt.schema.items, tokens):
        text = model.backbone.tokenizer.decode(ids[:token + 1])
        assert text.endswith(prompt.user[:prompt.item_ends[item] + 1])


def test_batching_does_not_change_probabilities(model, batch):
    prompts, plans, sqls = batch
    queries = [model.backbone.query_ids(sql) for sql in sqls]
    together = model.log_probs(model.read(prompts), plans, queries)
    for b in range(2):
        alone = model.log_probs(model.read(prompts[b:b + 1]), plans[b:b + 1], queries[b:b + 1])
        assert torch.allclose(together.plan[b, :len(plans[b]) + 1], alone.plan[0], atol=1e-4)
        assert torch.allclose(together.query[b, :len(queries[b])], alone.query[0], atol=1e-4)


@torch.no_grad()
def test_one_pass_agrees_with_step_by_step_generation(model, batch):
    """The query is the most likely one under the probabilities of the plan that was generated."""
    outputs = model.generate(model.read(batch[0]), max_query_tokens=4)
    vocabulary = range(model.backbone.output.weight.shape[0])
    for prompt, output in zip(batch[0], outputs):
        every_token = model.read([prompt]).repeat(len(vocabulary))
        for i, token in enumerate(output.query_ids):
            queries = [output.query_ids[:i] + [candidate] for candidate in vocabulary]
            log_probs = model.log_probs(every_token, [output.plan] * len(vocabulary), queries).query[:, i]
            assert log_probs.argmax() == token
            assert log_probs.exp().sum().item() == pytest.approx(1.0, abs=1e-3)


def test_samples_of_one_question_differ_and_use_known_codes(model, example):
    torch.manual_seed(0)
    prompt = build_prompt(example)
    outputs = model.generate(model.read([prompt]).repeat(6), max_query_tokens=5, sample=True)
    assert len({tuple(o.query_ids) for o in outputs}) > 1
    for output in outputs:
        assert 1 <= len(output.plan) <= model.config.max_steps
        assert all(set(step.items) <= set(prompt.schema.items) for step in output.plan)


def test_generation_leaves_the_context_unchanged(model, example):
    context = model.read([build_prompt(example)])
    assert model.generate(context, 5) == model.generate(context, 5)


def test_unknown_items_are_rejected(model, example):
    context = model.read([build_prompt(example)])
    with pytest.raises(ValueError):
        model.log_probs(context, [(Step(("FROM",), ("planet",)),)], [[1]])


def test_save_and_load(model, tokenizer, example, tmp_path):
    model.model.save_pretrained(tmp_path / "base")
    tokenizer.save_pretrained(tmp_path / "base")
    torch.manual_seed(1)
    settings = {"device": "cpu", "dtype": torch.float32}
    trained = LatentSQL.from_pretrained(str(tmp_path / "base"), lora=LoraSettings(rank=2, alpha=4), **settings)
    with torch.no_grad():
        for parameter in [*trained.adapter_parameters(), *trained.selector.parameters()]:
            parameter.add_(0.02 * torch.randn_like(parameter))
    trained.model.eval()
    trained.save(tmp_path / "trained")
    loaded = LatentSQL.load(tmp_path / "trained", **settings)
    loaded.model.eval()
    assert loaded.adapter_parameters()
    prompt, plan = build_prompt(example), compile_plan(example.gold_sql, load_schema(example.database))
    before, after = (m.log_probs(m.read([prompt]), [plan], [[5, 6, 7]]) for m in (trained, loaded))
    assert torch.allclose(before.plan, after.plan, atol=1e-5)
    assert torch.allclose(before.query, after.query, atol=1e-5)
    assert isinstance(loaded.model.get_base_model(), LlamaForCausalLM)


def test_vote_returns_a_query_with_the_most_frequent_result(model, example, monkeypatch):
    from latentsql.model import Generation

    sqls = ["SELECT 1", "SELECT nothing", "SELECT 2", "SELECT nothing", "SELECT 4 / 2", "SELECT nothing"]
    monkeypatch.setattr(model, "generate", lambda *_, **__: [Generation((), [], sql) for sql in sqls])
    assert predict_by_vote(model, example, votes=6).sql == "SELECT 2"


def test_predict(model, example, monkeypatch):
    generate = model.generate
    monkeypatch.setattr(model, "generate", lambda context: generate(context, max_query_tokens=4))
    assert predict(model, example).plan


@pytest.mark.parametrize("scopes", [True, False])
@pytest.mark.parametrize("relations", [True, False])
@pytest.mark.parametrize("budget", [8, 16])
def test_ablation_masks(model, database, scopes, relations, budget):
    from latentsql import PlanConfig, build_records

    config = PlanConfig(max_steps=budget, scopes=scopes, relations=relations)
    latent = LatentSQL(model.model, model.backbone.tokenizer, config)
    sql = ("WITH totals AS (SELECT city_id, SUM(visitors) AS n FROM museum GROUP BY city_id) "
           "SELECT city_id FROM totals WHERE n > (SELECT AVG(n) FROM totals) ORDER BY n")
    record, = build_records(latent, [Example("Which cities?", database, sql)])
    assert len(record.plan) == min(9, budget)
    book, = latent.read([record.prompt]).codebooks
    assert ("Q0" in book.operators) == scopes
    assert ("COL_0" in book.operators) == relations
    for step in record.plan:
        decoded = book.step(book.mask(step))
        assert set(decoded.operators) == set(step.operators)
        assert set(decoded.items) == set(step.items)
