"""Check score-function gradients, especially reward stop-gradient and masks."""

from types import SimpleNamespace

import pytest
import torch

from verl.trainer.ppo.core_algos import compute_self_distillation_loss


def config(**changes):
    values = dict(full_logit_distillation=False, alpha=1.0, is_clip=None,
                  gradient_mode="sequence_pg", sequence_reward_reduction="mean")
    return SimpleNamespace(**(values | changes))


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("mode", ["token_pg", "sequence_pg"])
def test_sampled_reward_gradient(mode, reduction):
    student = torch.tensor([[-1., -2., -3.], [-2., -1., -4.]], requires_grad=True)
    teacher = torch.tensor([[-2., -1., -9.], [-1., -2., -8.]], requires_grad=True)
    mask = torch.tensor([[1., 1., 0.], [1., 0., 0.]])
    loss, _ = compute_self_distillation_loss(
        student, teacher, mask, config(gradient_mode=mode, sequence_reward_reduction=reduction))
    reward = (teacher - student).detach()
    if mode == "sequence_pg":
        reward = (reward * mask).sum(-1, keepdim=True)
        if reduction == "mean":
            reward = reward / mask.sum(-1, keepdim=True)
    loss.backward()
    torch.testing.assert_close(student.grad, -reward * mask / mask.sum())
    assert teacher.grad is None


@pytest.mark.parametrize("alpha", [0., 0.5, 1.])
@pytest.mark.parametrize("topk", [False, True])
def test_distribution_reward_has_no_gradient_through_logits(alpha, topk):
    logits = torch.tensor([[[1., 0., -1.], [0., 1., -1.]]], requires_grad=True)
    teacher_logits = torch.tensor([[[0., 1., -1.], [1., 0., -1.]]], requires_grad=True)
    logp, logq = logits.log_softmax(-1), teacher_logits.log_softmax(-1)
    sampled = torch.tensor([[-1., -2.]], requires_grad=True)
    mask = torch.ones_like(sampled)
    kwargs = (dict(student_topk_log_probs=logp[..., :2], teacher_topk_log_probs=logq[..., :2])
              if topk else dict(student_all_log_probs=logp, teacher_all_log_probs=logq))
    cfg = config(full_logit_distillation=True, alpha=alpha,
                 distillation_topk=2 if topk else None, distillation_add_tail=True)
    direct, _ = compute_self_distillation_loss(sampled, sampled, mask,
                                              SimpleNamespace(**(vars(cfg) | {"gradient_mode": "direct"})),
                                              **kwargs)
    loss, _ = compute_self_distillation_loss(sampled, sampled, mask, cfg, **kwargs)
    loss.backward()
    torch.testing.assert_close(sampled.grad, direct.detach().expand_as(sampled) / 2)
    assert logits.grad is None
    assert teacher_logits.grad is None


def test_empty_and_partial_sequence_masks():
    student = torch.tensor([[-1., -2.], [-3., -4.]], requires_grad=True)
    teacher = torch.zeros_like(student, requires_grad=True)
    for target_mask in [torch.zeros(2), torch.tensor([1., 0.]), torch.tensor([[1., 0.], [0., 0.]])]:
        loss, _ = compute_self_distillation_loss(
            student, teacher, torch.ones_like(student), config(), self_distillation_mask=target_mask)
        assert torch.isfinite(loss)
        grad, = torch.autograd.grad(loss, student)
        if not target_mask.any():
            assert loss.item() == 0
            assert not grad.any()
        assert not grad[1].any()


def test_is_weights_apply_after_pooling_and_are_detached():
    student = torch.tensor([[-1., -2.]], requires_grad=True)
    teacher = torch.tensor([[-2., -1.]], requires_grad=True)
    old = torch.tensor([[-2., -2.]], requires_grad=True)
    weights = torch.tensor([[0.5, 1.]])
    # Use nonzero reward mean to expose both token weights.
    teacher = teacher - 1
    loss, _ = compute_self_distillation_loss(
        student, teacher, torch.ones_like(student), config(is_clip=2.),
        old_log_probs=old, rollout_is_weights=weights)
    loss.backward()
    torch.testing.assert_close(student.grad, torch.tensor([[0.5, 0.5]]))
    assert old.grad is None


def test_token_pg_matches_original_sampled_loss():
    student = torch.tensor([[-1., -2.]], requires_grad=True)
    teacher = torch.tensor([[-3., -1.]])
    args = (student, teacher, torch.ones_like(student))
    a, _ = compute_self_distillation_loss(*args, config(gradient_mode="direct"))
    b, _ = compute_self_distillation_loss(*args, config(gradient_mode="token_pg"))
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(torch.autograd.grad(a, student)[0], torch.autograd.grad(b, student)[0])
