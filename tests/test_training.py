import pytest
import torch

from latentsql import Example, RLConfig, SupervisedConfig, build_records, train_rl, train_supervised
from latentsql.model.latent import LogProbs
from latentsql.training.rl import clipped_loss
from latentsql.training.supervised import supervised_loss

pytest_plugins = ["tests.fixtures"]


@pytest.fixture
def records(model, example, database):
    examples = [example, Example("All cities?", database, "SELECT name FROM city"),
                Example("Broken?", database, "SELECT nothing FROM city")]
    return build_records(model, examples)


def test_records_leave_out_failing_and_long_examples(model, example, records):
    assert [r.example.question for r in records] == [example.question, "All cities?"]
    assert build_records(model, [example], SupervisedConfig(max_example_tokens=100)) == []


def test_supervised_loss_is_the_sum_over_records(model, records):
    together = supervised_loss(model, records)
    alone = sum(supervised_loss(model, [r]) for r in records)
    assert together.item() == pytest.approx(alone.item(), abs=1e-3)


def test_supervised_training_learns_plan_and_query(model, database):
    records = build_records(model, [Example("All cities?", database, "SELECT name FROM city"),
                                    Example("How many?", database, "SELECT COUNT(*) FROM museum")])
    config = SupervisedConfig(epochs=150, learning_rate=1e-2, late_learning_rate=3e-3, head_learning_rate=1e-2,
                              batch_size=2)
    losses = train_supervised(model, records, config)
    assert losses[-1] < 0.1 * losses[0]
    outputs = model.generate(model.read([r.prompt for r in records]), max_query_tokens=60)
    for output, record in zip(outputs, records):
        assert output.sql == record.example.gold_sql
        assert [set(s.items) for s in output.plan] == [set(s.items) for s in record.plan]


def test_clipping_stops_the_gradient_outside_the_range():
    old = LogProbs(torch.zeros(1, 2), torch.zeros(1, 1))
    plan = torch.tensor([[0.5, 0.0]], requires_grad=True)
    clipped_loss(LogProbs(plan, torch.zeros(1, 1)), old, torch.tensor([1.0]), 0.2).backward()
    assert plan.grad.tolist() == [[0.0, -1.0]]


class ShortPlans:
    """Rewards plans of one step, which the reward sees through the query: the model writes one token."""

    def __init__(self, model):
        self.model, self.last = model, []
        generate = model.generate
        model.generate = lambda *args, **kwargs: self._remember(generate(*args, **kwargs))

    def _remember(self, outputs):
        self.last = outputs
        return outputs

    def score(self, example, queries):
        assert queries == [o.sql for o in self.last]
        return [float(len(o.plan) == 1) for o in self.last]


def test_reinforcement_learning_changes_the_plans(model, records):
    config = RLConfig(questions=2, visits=25, head_learning_rate=3e-2, learning_rate=1e-3, max_query_tokens=2,
                      batch_questions=2)
    history = train_rl(model, records, ShortPlans(model), config)
    assert len(history) == 25
    assert sum(history[-5:]) / 5 > sum(history[:5]) / 5 + 0.2
