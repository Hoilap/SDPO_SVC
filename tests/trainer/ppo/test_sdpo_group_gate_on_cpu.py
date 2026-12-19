"""Group selection, nonnegative normalization, and SDPO gradient contracts."""

import ast
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.core_algos import compute_self_distillation_loss
from verl.trainer.ppo.sdpo_group import compute_sdpo_group_weights, sdpo_has_weighted_targets
from verl.workers.config.actor import SelfDistillationConfig


def group_weights(rewards, uids, eligible=None, **kwargs):
    scores = torch.tensor(rewards, dtype=torch.float32).unsqueeze(-1)
    eligible = torch.ones(len(uids), dtype=torch.bool) if eligible is None else torch.tensor(eligible)
    return compute_sdpo_group_weights(scores, uids, eligible, **kwargs)


def test_interleaved_mixed_constant_and_singleton_groups():
    weights, advantages, metrics = group_weights(
        [0, 1, 1, 0, 1, 0, 1], ["mixed", "correct", "mixed", "wrong", "correct", "wrong", "single"]
    )
    torch.testing.assert_close(weights, torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
    assert advantages[0] < 0 and advantages[2] > 0
    assert metrics["self_distillation/group_informative_fraction"] == 0.25
    order = torch.tensor([6, 4, 2, 0, 3, 5, 1])
    rewards = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    uids = np.array(["mixed", "correct", "mixed", "wrong", "correct", "wrong", "single"])
    shuffled, _, _ = group_weights(rewards[order].tolist(), uids[order])
    torch.testing.assert_close(shuffled, weights[order])


def test_abs_advantage_weights_mean_one_and_respect_teacher_eligibility():
    weights, advantages, _ = group_weights([0, 0, 0, 1], ["a"] * 4, weighting="abs_advantage")
    torch.testing.assert_close(weights, torch.tensor([2 / 3, 2 / 3, 2 / 3, 2.0]))
    assert weights.mean() == 1
    assert advantages.mean().abs() < 1e-6
    eligible, _, _ = group_weights([0, 0, 0, 1], ["a"] * 4, eligible=[1, 0, 0, 1], weighting="abs_advantage")
    torch.testing.assert_close(eligible, torch.tensor([0.5, 0.0, 0.0, 1.5]))
    scaled, _, _ = group_weights([10, 10, 10, 12], ["a"] * 4, weighting="abs_advantage")
    torch.testing.assert_close(scaled, weights)


def test_gate_only_keeps_original_weights_and_low_variance_is_inactive():
    weights, _, _ = group_weights([0.0, 1e-8], ["a", "a"])
    assert not weights.any()
    disabled, _, _ = group_weights([1.0, 1.0], ["a", "a"], gate=False)
    torch.testing.assert_close(disabled, torch.ones(2))


@pytest.mark.parametrize("rewards", [[0.0, 0.0], [1.0, 1.0], [0.0, 1e-8], [1.0]])
def test_weighting_without_gate_keeps_constant_and_singleton_groups(rewards):
    weights, _, _ = group_weights(rewards, ["a"] * len(rewards), gate=False, weighting="abs_advantage")
    torch.testing.assert_close(weights, torch.ones(len(rewards)))


def test_weighting_without_gate_preserves_original_teacher_mask_on_fallback():
    weights, _, _ = group_weights([1.0, 1.0], ["a", "a"], eligible=[1, 0], gate=False, weighting="abs_advantage")
    torch.testing.assert_close(weights, torch.tensor([1.0, 0.0]))
    # A mixed-reward group may have only mean-reward members eligible to distill.
    weights, _, _ = group_weights([0.0, 1.0, 2.0], ["a"] * 3, eligible=[0, 1, 0], gate=False, weighting="abs_advantage")
    torch.testing.assert_close(weights, torch.tensor([0.0, 1.0, 0.0]))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_invalid_rewards_fail(bad):
    with pytest.raises(ValueError, match="finite"):
        group_weights([0, bad], ["a", "a"])


@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm"])
@pytest.mark.parametrize("empty_mask", [False, True])
def test_empty_group_loss_and_gradient_are_zero(mode, empty_mask):
    logits = torch.randn(2, 3, 4, requires_grad=True)
    logp = logits.log_softmax(-1)
    logq = torch.randn_like(logits).log_softmax(-1)
    loss, _ = compute_self_distillation_loss(
        logp[..., 0],
        logq[..., 0],
        torch.ones(2, 3),
        SelfDistillationConfig(alpha=0.5, is_clip=None),
        student_all_log_probs=logp,
        teacher_all_log_probs=logq,
        self_distillation_mask=torch.zeros(2) if empty_mask else torch.ones(2),
        self_distillation_sample_weights=torch.zeros(2),
        loss_agg_mode=mode,
    )
    assert torch.isfinite(loss) and loss == 0
    loss.backward()
    assert not logits.grad.any()


def test_sample_weight_is_not_cancelled_by_microbatch_normalization():
    logits = torch.tensor([[[1.0, 0.0, -1.0], [0.0, 1.0, -1.0]]], requires_grad=True)
    logp = logits.log_softmax(-1)
    logq = torch.zeros_like(logits).log_softmax(-1)
    cfg = SelfDistillationConfig(alpha=0.5, is_clip=None)
    kwargs = dict(student_all_log_probs=logp, teacher_all_log_probs=logq)
    args = (logp[..., 0], logq[..., 0], torch.ones(1, 2), cfg)
    original, _ = compute_self_distillation_loss(*args, **kwargs)
    weight = torch.tensor([2.0], requires_grad=True)
    weighted, _ = compute_self_distillation_loss(*args, **kwargs, self_distillation_sample_weights=weight)
    torch.testing.assert_close(weighted, 2 * original)
    (expected,) = torch.autograd.grad(original, logits, retain_graph=True)
    weighted.backward()
    torch.testing.assert_close(logits.grad, 2 * expected)
    assert weight.grad is None
    with pytest.raises(ValueError, match="nonnegative"):
        compute_self_distillation_loss(*args, **kwargs, self_distillation_sample_weights=-weight)


def test_precomputed_weights_survive_dataproto_reorder_and_microbatch_split():
    weights, _, _ = group_weights([0, 0, 0, 1], ["a"] * 4, weighting="abs_advantage")
    batch = DataProto.from_dict(
        tensors={"self_distillation_sample_weights": weights, "response_mask": torch.ones(4, 2)}
    )
    batch.reorder(torch.tensor([3, 0, 2, 1]))
    selected = batch.select(batch_keys=["self_distillation_sample_weights", "response_mask"])
    pieces = selected.split(1)
    assert len(pieces) == 4
    torch.testing.assert_close(pieces[0].batch["self_distillation_sample_weights"], torch.tensor([2.0]))


def test_teacher_targets_and_padding_participate_in_empty_minibatch_decision():
    response_mask = torch.tensor([[1, 1], [0, 0]])
    assert not sdpo_has_weighted_targets(response_mask, torch.ones(2), torch.tensor([0.0, 1.0]))
    assert sdpo_has_weighted_targets(response_mask, torch.ones(2), torch.tensor([1.0, 0.0]))
    assert not sdpo_has_weighted_targets(response_mask, torch.zeros(2), torch.ones(2))


def production_trainer_method():
    """Load the production method without starting/importing Ray trainer services."""
    path = Path("verl/trainer/ppo/ray_trainer.py")
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RayPPOTrainer")
    method = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_maybe_build_self_distillation_batch"
    )
    namespace = dict(
        torch=torch,
        DataProto=DataProto,
        Optional=Optional,
        compute_sdpo_group_weights=compute_sdpo_group_weights,
        compute_position_id_with_mask=lambda mask: mask.cumsum(-1) - 1,
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[method.name]


def test_trainer_adds_global_group_weights_before_actor_sharding():
    from omegaconf import OmegaConf

    class Tokenizer:
        def decode(self, ids, **kwargs):
            return "answer"

        def apply_chat_template(self, messages, **kwargs):
            return {
                "input_ids": torch.ones(len(messages), 2, dtype=torch.long),
                "attention_mask": torch.ones(len(messages), 2, dtype=torch.long),
            }

    cfg = OmegaConf.create(
        dict(
            policy_loss=dict(loss_mode="sdpo"),
            self_distillation=dict(
                group_reward_gate=True,
                group_reward_weighting="none",
                group_reward_epsilon=1e-6,
                success_reward_threshold=0.5,
                dont_reprompt_on_self_success=True,
                include_environment_feedback=True,
                max_reprompt_len=100,
                reprompt_template="{prompt}{solution}{feedback}",
                solution_template="{successful_previous_attempt}",
                feedback_template="{feedback_raw}",
            ),
        )
    )
    fake = SimpleNamespace(
        config=SimpleNamespace(
            actor_rollout_ref=SimpleNamespace(actor=cfg), data=SimpleNamespace(apply_chat_template_kwargs={})
        ),
        tokenizer=Tokenizer(),
        _collect_feedback=lambda **kw: ["feedback"] * 4,
        _collect_solutions_by_uid=lambda *a, **kw: {"a": [2], "b": [1, 3]},
        _get_solution=lambda *a: None,
    )
    raw = np.empty(4, dtype=object)
    raw[:] = [[{"role": "user", "content": "question"}]] * 4
    batch = DataProto.from_dict(
        tensors={
            "responses": torch.ones(4, 2, dtype=torch.long),
            "response_mask": torch.ones(4, 2),
            "input_ids": torch.ones(4, 2, dtype=torch.long),
        },
        non_tensors={"raw_prompt": raw, "uid": np.array(["a", "b", "a", "b"])},
    )
    targets, _ = production_trainer_method()(fake, batch, torch.tensor([[0.0], [1.0], [1.0], [1.0]]))
    torch.testing.assert_close(targets.batch["self_distillation_sample_weights"], torch.tensor([1.0, 0.0, 1.0, 0.0]))


@pytest.mark.parametrize("weighting", ["signed_advantage", "invalid"])
def test_configuration_rejects_signed_weights(weighting):
    with pytest.raises(ValueError, match="group_reward_weighting"):
        SelfDistillationConfig(group_reward_weighting=weighting)


def production_actor_update():
    """Exercise production control flow using a CPU model, without FSDP kernels."""
    from verl.utils.py_functional import append_to_dict

    path = Path("verl/workers/actor/dp_actor.py")
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DataParallelPPOActor")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "update_policy")
    method.decorator_list = []
    namespace = dict(
        torch=torch,
        DataProto=DataProto,
        get_device_id=lambda: "cpu",
        sdpo_has_weighted_targets=sdpo_has_weighted_targets,
        append_to_dict=append_to_dict,
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[method.name]


def test_globally_empty_actor_minibatch_skips_adam_decay_momentum_and_teacher():
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.1)
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()  # Seed nonzero Adam momentum, which must not drift on an empty group.
    optimizer.zero_grad()
    before = model.weight.detach().clone()
    step = optimizer.state[model.weight]["step"].clone()
    cfg = SimpleNamespace(
        policy_loss={"loss_mode": "sdpo"},
        self_distillation={},
        use_kl_loss=False,
        entropy_coeff=0.0,
        ppo_epochs=1,
        ppo_mini_batch_size=2,
    )

    def unexpected(*args, **kwargs):
        raise AssertionError("An empty minibatch must skip forward, optimizer, and teacher EMA")

    actor = SimpleNamespace(
        actor_module=model,
        actor_optimizer=optimizer,
        config=cfg,
        use_prefix_grouper=False,
        _has_non_empty_multi_modal_inputs=lambda value: False,
        _optimizer_step=unexpected,
        _update_teacher=unexpected,
        _forward_micro_batch=unexpected,
    )
    tensors = {
        key: torch.ones(2, 2)
        for key in [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
            "teacher_input_ids",
            "teacher_attention_mask",
            "teacher_position_ids",
        ]
    }
    tensors.update(self_distillation_mask=torch.ones(2), self_distillation_sample_weights=torch.zeros(2))
    batch = DataProto.from_dict(tensors=tensors, meta_info={"temperature": 1.0})
    metrics = production_actor_update()(actor, batch)
    assert metrics["self_distillation/skipped_group_minibatch"] == [1.0]
    torch.testing.assert_close(model.weight, before)
    torch.testing.assert_close(optimizer.state[model.weight]["step"], step)


def distributed_actor_gate_worker(rank, init_file, results_dir):
    """A rank with no local targets must still join the nonempty global update."""
    torch.distributed.init_process_group(
        "gloo", init_method="file://" + init_file, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        outcomes = []
        for globally_active in (False, True):
            model = torch.nn.Linear(1, 1, bias=False)
            cfg = SimpleNamespace(
                policy_loss={"loss_mode": "sdpo"},
                self_distillation=SimpleNamespace(
                    full_logit_distillation=True, distillation_topk=None, get=lambda key, default: default
                ),
                use_kl_loss=False,
                entropy_coeff=0.0,
                ppo_epochs=1,
                ppo_mini_batch_size=2,
                ppo_micro_batch_size_per_gpu=1,
                use_dynamic_bsz=False,
                calculate_entropy=False,
                loss_agg_mode="token-mean",
            )

            def forward(*args, **kwargs):
                raise RuntimeError("reached_student_forward")

            actor = SimpleNamespace(
                actor_module=model,
                actor_optimizer=torch.optim.AdamW(model.parameters()),
                config=cfg,
                use_prefix_grouper=False,
                _has_non_empty_multi_modal_inputs=lambda value: False,
                _update_teacher=lambda: None,
                _forward_micro_batch=forward,
            )
            tensors = {
                key: torch.ones(2, 2)
                for key in [
                    "responses",
                    "response_mask",
                    "input_ids",
                    "attention_mask",
                    "position_ids",
                    "old_log_probs",
                    "advantages",
                    "teacher_input_ids",
                    "teacher_attention_mask",
                    "teacher_position_ids",
                ]
            }
            # In the second phase only rank 1 has targets; rank 0 must not skip.
            tensors.update(
                self_distillation_mask=torch.ones(2),
                self_distillation_sample_weights=torch.full((2,), float(globally_active and rank == 1)),
            )
            batch = DataProto.from_dict(tensors=tensors, meta_info={"temperature": 1.0})
            try:
                metrics = production_actor_update()(actor, batch)
            except RuntimeError as error:
                if str(error) != "reached_student_forward":
                    raise
                outcomes.append("forward")
            else:
                assert metrics["self_distillation/skipped_group_minibatch"] == [1.0]
                outcomes.append("skipped")
        Path(results_dir, f"rank-{rank}.json").write_text(json.dumps(outcomes))
    finally:
        torch.distributed.destroy_process_group()


def test_two_rank_gate_skips_only_globally_empty_minibatches(tmp_path):
    torch.multiprocessing.spawn(
        distributed_actor_gate_worker,
        args=(str(tmp_path / "rendezvous"), str(tmp_path)),
        nprocs=2,
        join=True,
    )
    for rank in range(2):
        assert json.loads((tmp_path / f"rank-{rank}.json").read_text()) == ["skipped", "forward"]
