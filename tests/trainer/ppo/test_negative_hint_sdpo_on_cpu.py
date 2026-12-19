from types import SimpleNamespace

import pytest
import torch

from verl.trainer.ppo.core_algos import compute_self_distillation_loss


@pytest.mark.parametrize("use_topk", [False, True])
def test_hint_jsd_difference_backpropagates_the_weighted_global_token_mean(use_topk):
    student = torch.tensor([0.7, 0.2, 0.08, 0.02])
    other = torch.tensor([0.1, 0.4, 0.2, 0.3])
    student_logits = student.log().repeat(2, 3, 1).requires_grad_()
    student_probs = student_logits.softmax(-1)
    positive_probs = torch.stack((other, student, other)).repeat(2, 1, 1).requires_grad_()
    negative_probs = torch.stack((student, other, student)).repeat(2, 1, 1).requires_grad_()
    log_probs = torch.tensor([[-1.0, -2.0, -3.0], [-1.5, -2.5, -3.5]], requires_grad=True)
    response_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    sample_weights = torch.tensor([2.0, 0.75], requires_grad=True)
    rollout_weights = torch.tensor([[0.5, 1.25, 1.0], [1.5, 1.0, 1.0]], requires_grad=True)
    ratios = torch.tensor([[0.5, 3.0, 1.0], [1.25, 1.0, 1.0]])
    old_log_probs = (log_probs.detach() - ratios.log()).requires_grad_()
    config = SimpleNamespace(
        full_logit_distillation=True,
        distillation_topk=2 if use_topk else None,
        distillation_add_tail=True,
        alpha=0.5,
        gradient_mode="direct",
        negative_hint=True,
        is_clip=2.0,
    )

    def coarsen(probs):
        return torch.cat((probs[..., :2], probs[..., 2:].sum(-1, keepdim=True)), dim=-1)

    def jsd(p, q):
        mean = (p + q) / 2
        return ((p * (p / mean).log() + q * (q / mean).log()).sum(-1)) / 2

    suffix = "topk_log_probs" if use_topk else "all_log_probs"
    distributions = {
        f"{name}_{suffix}": (probs[..., :2] if use_topk else probs).log()
        for name, probs in [
            ("student", student_probs),
            ("teacher", positive_probs),
            ("negative_teacher", negative_probs),
        ]
    }
    prepare = coarsen if use_topk else lambda probs: probs
    expected_delta = (
        jsd(prepare(student_probs), prepare(positive_probs.detach()))
        - jsd(prepare(student_probs), prepare(negative_probs.detach()))
    )
    expected_weights = sample_weights.detach()[:, None] * ratios.clamp_max(2.0) * rollout_weights.detach()
    token_count = response_mask.sum()
    expected_loss = (response_mask * expected_weights * expected_delta).sum() / token_count
    expected_grad, = torch.autograd.grad(expected_loss, student_logits, retain_graph=True)

    # The two shards have unequal valid lengths. FSDP averages their gradients.
    shard_losses = []
    for row in range(len(response_mask)):
        shard = slice(row, row + 1)
        loss, _ = compute_self_distillation_loss(
            log_probs[shard], log_probs[shard].detach(), response_mask[shard], config,
            old_log_probs=old_log_probs[shard],
            rollout_is_weights=rollout_weights[shard],
            self_distillation_sample_weights=sample_weights[shard],
            batch_num_tokens=token_count,
            dp_size=2,
            **{name: value[shard] for name, value in distributions.items()},
        )
        shard_losses.append(loss)
    actual_loss = torch.stack(shard_losses).mean()
    torch.testing.assert_close(actual_loss, expected_loss)
    actual_loss.backward()
    torch.testing.assert_close(student_logits.grad, expected_grad)
    assert all(tensor.grad is None for tensor in (
        log_probs, old_log_probs, positive_probs, negative_probs, sample_weights, rollout_weights
    ))


def test_missing_hint_pair_has_zero_loss_and_gradient():
    student_logits = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], requires_grad=True)
    sample = torch.zeros(1, 2)
    config = SimpleNamespace(full_logit_distillation=True, distillation_topk=None,
                             alpha=0.5, gradient_mode="direct", negative_hint=True, is_clip=None)
    loss, _ = compute_self_distillation_loss(
        sample, sample, torch.ones_like(sample), config,
        self_distillation_mask=torch.zeros(1),
        student_all_log_probs=student_logits.log_softmax(-1),
        teacher_all_log_probs=torch.full_like(student_logits, -0.69314718),
        negative_teacher_all_log_probs=student_logits.detach().flip(-1).log_softmax(-1),
        batch_num_tokens=torch.zeros(()),
    )
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(student_logits.grad, torch.zeros_like(student_logits))
