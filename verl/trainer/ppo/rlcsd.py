"""RLCSD with verified same-query sibling hints (arXiv:2606.11709v2)."""

from collections import defaultdict

import numpy as np
import torch


def select_hints(uids, successes, has_response, max_negative_hints, rng):
    """Return (target, positive, negatives) for targets with both kinds of hint."""
    groups = defaultdict(list)
    for index, uid in enumerate(uids):
        if has_response[index]:
            groups[uid].append(index)

    pairs = []
    for group in groups.values():
        positive = [index for index in group if successes[index]]
        negative = [index for index in group if not successes[index]]
        for target in group:
            pos = [index for index in positive if index != target]
            neg = [index for index in negative if index != target]
            if pos and neg:
                negatives = rng.choice(neg, size=min(max_negative_hints, len(neg)), replace=False)
                pairs.append((target, int(rng.choice(pos)), negatives.tolist()))
    return pairs


def teacher_messages(messages, hint):
    """Use an identical template for every hint, preserving the original conversation."""
    last = messages[-1]
    if last["role"] != "user" or not isinstance(last["content"], str):
        raise ValueError("RLCSD expects the training prompt to end in a text user message.")
    return [
        *messages[:-1],
        {**last, "content": (
            f"{last['content']}\n\nHere is a reference attempt at the same task:\n"
            f"<reference>\n{hint}\n</reference>\n\nSolve the original task independently."
        )},
    ]


def binary_group_advantage(successes, uids, response_mask, epsilon=1e-6):
    """Paper Eq. 8 with population variance of binary verifier outcomes."""
    _, inverse = np.unique(uids, return_inverse=True)
    groups = torch.as_tensor(inverse, device=successes.device)
    scores = successes.float()
    counts = torch.bincount(groups).clamp_min(1)
    mean = (torch.bincount(groups, weights=scores, minlength=len(counts)) / counts)[groups]
    std = (mean * (1 - mean)).sqrt()
    return ((scores - mean) / (std + epsilon)).unsqueeze(-1) * response_mask


def log_mean_probability(log_probs):
    """Marginalize negative hints uniformly in probability space."""
    return log_probs.float().logsumexp(dim=0) - np.log(log_probs.shape[0])


@torch.no_grad()
def prepare_advantages(advantages, contrast, response_mask, *, tau, scale, threshold, weight):
    """Modulate the verifier advantage and normalize the two paths independently."""
    response_mask = response_mask.bool()
    residual = scale * (contrast / tau).tanh()
    selected = (residual.abs() > threshold) & response_mask & (advantages != 0)
    unselected = response_mask & ~selected
    sign = advantages.sign()
    modulated = sign * (sign * (advantages + residual)).clamp_min(0)
    path_weights = (
        unselected / unselected.sum(dim=-1, keepdim=True).clamp_min(1)
        + weight * selected / selected.sum(dim=-1, keepdim=True).clamp_min(1)
    )
    return torch.where(selected, modulated, advantages), path_weights, selected


def compute_policy_loss_rlcsd(
    old_log_prob, log_prob, advantages, response_mask, loss_agg_mode="seq-mean-token-mean",
    config=None, rollout_is_weights=None, *, rlcsd_path_weights,
):
    """Clipped PPO surrogate averaged over rollouts after per-path normalization."""
    log_ratio = log_prob.float() - old_log_prob.float()
    ratio = log_ratio.clamp(-20, 20).exp()
    epsilon = config.clip_ratio
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon) * advantages
    surrogate = ratio * advantages
    per_token = -torch.minimum(surrogate, clipped) * rlcsd_path_weights
    if rollout_is_weights is not None:
        per_token = per_token * rollout_is_weights
    loss = per_token.sum(dim=-1).mean()
    token_count = response_mask.sum().clamp_min(1)
    return loss, {
        "actor/pg_clipfrac": (((clipped < surrogate) & response_mask.bool()).sum() / token_count).item(),
        "actor/ppo_kl": (-(log_ratio * response_mask).sum() / token_count).item(),
    }
