"""Reward-based group gates and nonnegative weights for direct SDPO losses."""

import math

import torch


@torch.no_grad()
def compute_sdpo_group_weights(
    token_level_scores: torch.Tensor,
    uids,
    eligible: torch.Tensor,
    *,
    gate: bool = True,
    weighting: str = "none",
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute on the complete rollout batch, before sharding or microbatching.

    Rewards are raw environment scores, without KL penalties. Population std is
    used for z scores. abs_advantage weights have mean one over eligible members.
    With gate=False, groups with no usable relative signal fall back to uniform
    eligible weights rather than silently acting as a gate. Signed divergence weights
    are deliberately unsupported: they would reward disagreement with teacher.
    """
    if weighting not in {"none", "abs_advantage"}:
        raise ValueError("group_reward_weighting must be none or abs_advantage")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("group_reward_epsilon must be finite and positive")
    if token_level_scores.ndim != 2:
        raise ValueError("Expected token_level_scores with shape (batch, response_length)")
    size = token_level_scores.shape[0]
    if len(uids) != size or eligible.shape != (size,):
        raise ValueError("uids and eligible must have one entry per response")
    scores = token_level_scores.detach().float().sum(-1)
    if not torch.isfinite(scores).all():
        raise ValueError("SDPO group rewards must be finite")
    eligible = eligible.to(device=scores.device, dtype=torch.bool)
    groups = {}
    for index, uid in enumerate(uids):
        groups.setdefault(uid, []).append(index)
    weights = torch.zeros_like(scores)
    advantages = torch.zeros_like(scores)
    active_groups = 0
    stds = []
    for indices in groups.values():
        indices = torch.tensor(indices, device=scores.device, dtype=torch.long)
        rewards = scores[indices]
        std = rewards.std(unbiased=False)
        stds.append(std.item())
        informative = bool(std > epsilon)
        active_groups += int(informative)
        # Clamp low-variance groups to zero rather than amplify numerical noise.
        z = (rewards - rewards.mean()) / (std + epsilon) if informative else torch.zeros_like(rewards)
        advantages[indices] = z
        valid = eligible[indices]
        if gate and not informative:
            continue
        group_weights = valid.to(scores.dtype)
        if weighting == "abs_advantage":
            group_weights = z.abs() * valid
            count = valid.sum().clamp(min=1)
            mean = group_weights.sum() / count
            if mean > 0:
                group_weights = group_weights / mean
            elif not gate:
                group_weights = valid.to(scores.dtype)
        weights[indices] = group_weights
    metrics = {
        "self_distillation/group_reward_std_mean": sum(stds) / max(1, len(stds)),
        "self_distillation/group_informative_fraction": active_groups / max(1, len(groups)),
        "self_distillation/group_weight_nonzero_fraction": (weights > 0).float().mean().item() if size else 0.0,
        "self_distillation/group_weight_mean": weights.mean().item() if size else 0.0,
        "self_distillation/group_advantage_rms": advantages.square().mean().sqrt().item() if size else 0.0,
    }
    return weights, advantages, metrics


def sdpo_has_weighted_targets(response_mask, distillation_mask, sample_weights):
    """Return a scalar tensor so callers can reduce MAX across actor ranks."""
    mask = response_mask.bool()
    if distillation_mask.ndim == 1:
        distillation_mask = distillation_mask.unsqueeze(-1)
    mask = mask & distillation_mask.bool()
    return ((sample_weights > 0) & mask.any(-1)).any()
