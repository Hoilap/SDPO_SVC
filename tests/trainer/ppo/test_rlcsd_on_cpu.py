from types import SimpleNamespace

import numpy as np
import torch

from verl.trainer.ppo.rlcsd import (
    binary_group_advantage,
    compute_policy_loss_rlcsd,
    log_mean_probability,
    prepare_advantages,
    select_hints,
    teacher_messages,
)


def test_hints_are_verified_siblings_and_exclude_the_target():
    pairs = select_hints(
        uids=["a", "b", "a", "a", "b", "a"],
        successes=[True, False, True, False, False, False],
        has_response=[True, True, True, True, True, False],
        max_negative_hints=4,
        rng=np.random.default_rng(42),
    )
    assert pairs == [(0, 2, [3]), (2, 0, [3])]
    messages = [{"role": "system", "content": "System"}, {"role": "user", "content": "Task"}]
    positive = teacher_messages(messages, "right")
    negative = teacher_messages(messages, "wrong")
    assert positive[:-1] == negative[:-1] == messages[:-1]
    assert positive[-1]["content"].replace("right", "wrong") == negative[-1]["content"]
    assert messages[-1]["content"] == "Task"


def test_binary_advantage_and_negative_hint_probability_mixture():
    successes = torch.tensor([True, False, True, False, False])
    mask = torch.ones(5, 2)
    advantage = binary_group_advantage(successes, ["a", "a", "a", "a", "b"], mask)
    torch.testing.assert_close(advantage[:, 0], torch.tensor([1.0, -1.0, 1.0, -1.0, 0.0]))
    negatives = torch.tensor([[0.2, 0.1], [0.8, 0.2], [0.5, 0.9]])
    torch.testing.assert_close(log_mean_probability(negatives.log()).exp(), negatives.mean(0))


def test_two_path_loss_is_normalized_per_rollout_and_preserves_sign():
    base = torch.tensor([[0.1, 0.1, 0.1], [-0.1, -0.1, -0.1], [0.0, 0.0, 0.0]])
    contrast = torch.tensor([[0.0, 100.0, -100.0], [100.0, -100.0, 100.0], [100.0, -100.0, 100.0]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1]])
    advantages, weights, selected = prepare_advantages(
        base, contrast, mask, tau=1.3, scale=0.5, threshold=0.02, weight=0.5,
    )
    torch.testing.assert_close(
        advantages, torch.tensor([[0.1, 0.6, 0.0], [0.0, -0.6, -0.1], [0.0, 0.0, 0.0]]),
    )
    torch.testing.assert_close(weights, torch.tensor([[1.0, 0.25, 0.25], [0.25, 0.25, 0.0], [1 / 3] * 3]))
    assert selected.sum() == 4
    log_prob = torch.zeros_like(base, requires_grad=True)
    loss, _ = compute_policy_loss_rlcsd(
        torch.zeros_like(base), log_prob, advantages, mask,
        config=SimpleNamespace(clip_ratio=0.2), rlcsd_path_weights=weights,
    )
    torch.testing.assert_close(loss, torch.tensor(-0.1 / 3))
    loss.backward()
    torch.testing.assert_close(log_prob.grad, -advantages * weights / len(base))
