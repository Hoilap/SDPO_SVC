"""The paired launch plans must preserve every reward/advantage setting."""

import json
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[2]


def plan(arm, extra=()):
    output = subprocess.check_output([
        sys.executable, "-m", "experiments.continual.sdpo_reward_granularity",
        "--arm", arm, "--initial-model", "/tmp/base", "--train-files", "/tmp/train.parquet",
        "--val-files", "/tmp/val.parquet", "--output-root", f"/tmp/preview-{arm}",
        "--evaluate", "--dry-run",
        *extra,
    ], cwd=PROJECT, text=True)
    return json.loads(output)["commands"]


def test_only_learning_override_is_gradient_mode():
    baseline, sequence = plan("dense_js"), plan("sequence_js")
    left = dict(item.split("=", 1) for item in baseline[0][5:])
    right = dict(item.split("=", 1) for item in sequence[0][5:])
    differences = {key for key in left.keys() | right.keys() if left.get(key) != right.get(key)}
    assert differences == {"actor_rollout_ref.actor.self_distillation.gradient_mode",
                           "trainer.experiment_name", "trainer.default_local_dir"}
    assert left["actor_rollout_ref.actor.self_distillation.gradient_mode"] == "direct"
    assert right["actor_rollout_ref.actor.self_distillation.gradient_mode"] == "sequence_pg"
    for overrides in [left, right]:
        assert overrides["data.max_response_length"] == "2048"
        assert overrides["actor_rollout_ref.rollout.response_length"] == "2048"
        assert overrides["actor_rollout_ref.actor.self_distillation.alpha"] == "0.5"
        assert "actor_rollout_ref.actor.self_distillation.full_logit_distillation" not in overrides
        assert "actor_rollout_ref.actor.entropy_coeff" not in overrides
        assert "actor_rollout_ref.actor.use_kl_loss" not in overrides
        assert "algorithm.use_kl_in_reward" not in overrides
    for commands in [baseline, sequence]:
        evaluation = [cmd for cmd in commands if "experiments/continual/warmup_ab_evaluate.py" in cmd]
        assert len(evaluation) == 1
        for command in evaluation:
            assert command[command.index("--max-response-length") + 1] == "2048"
    assert left["+trainer.warmup_checkpoint_steps"] == right["+trainer.warmup_checkpoint_steps"] == "[93]"
    assert left["trainer.max_actor_ckpt_to_keep"] == right["trainer.max_actor_ckpt_to_keep"] == "1"


def test_group_gate_preview_changes_only_requested_group_controls():
    base = dict(item.split("=", 1) for item in plan("dense_js")[0][5:])
    gated = dict(item.split("=", 1) for item in plan("dense_js", [
        "--group-reward-gate", "--group-reward-weighting", "abs_advantage"])[0][5:])
    assert {k for k in base if base[k] != gated[k]} == {
        "actor_rollout_ref.actor.self_distillation.group_reward_gate",
        "actor_rollout_ref.actor.self_distillation.group_reward_weighting",
    }
    assert gated["actor_rollout_ref.actor.self_distillation.gradient_mode"] == "direct"
