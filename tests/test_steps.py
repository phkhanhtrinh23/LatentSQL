import itertools

import pytest
import torch

from latentsql.model.steps import choose_step, sample_step, step_log_prob, stop_log_prob

SCORES = torch.tensor([-2.0, 0.3, -1.0, -3.0])


def non_empty_sets(n):
    return [torch.tensor(bits) for bits in itertools.product([False, True], repeat=n) if any(bits)]


@pytest.mark.parametrize("scores", [SCORES, SCORES - 12, SCORES - 1000])
def test_probabilities_of_non_empty_sets_add_up_to_one(scores):
    total = sum(step_log_prob(scores, chosen).exp() for chosen in non_empty_sets(4))
    assert total.item() == pytest.approx(1.0, abs=1e-4)


def test_probabilities_of_whole_plans_add_up_to_one():
    stop, max_steps, total = torch.tensor(-0.4), 3, 0.0
    for length in range(1, max_steps + 1):
        go_on = sum(stop_log_prob(stop, False, t, max_steps) for t in range(length))
        total += (go_on + stop_log_prob(stop, True, length, max_steps)).exp().item()
    assert total == pytest.approx(1.0, abs=1e-6)


def test_samples_follow_the_probabilities():
    torch.manual_seed(0)
    n = 20_000
    draws = torch.stack([sample_step(SCORES) for _ in range(n)])
    for chosen in non_empty_sets(4):
        expected = step_log_prob(SCORES, chosen).exp().item()
        observed = (draws == chosen).all(1).float().mean().item()
        assert observed == pytest.approx(expected, abs=4 * (expected / n) ** 0.5 + 1e-3)


def test_unlikely_sets_have_finite_gradients():
    scores = torch.full((5,), -40.0, requires_grad=True)
    step_log_prob(scores, torch.tensor([True, False, False, False, False])).backward()
    assert scores.grad.isfinite().all()


def test_greedy_choice_is_never_empty():
    assert choose_step(torch.tensor([1.0, -1.0, 2.0])).tolist() == [True, False, True]
    assert choose_step(torch.tensor([-3.0, -1.0, -2.0])).tolist() == [False, True, False]
