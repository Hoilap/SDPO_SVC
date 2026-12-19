"""The weight-only Math recipe uses 50 steps and retains other 579948 settings."""

import json

from experiments.continual.math_warmup_ab import training_command
from experiments.continual.sdpo_group_math import make_command


def test_weight_only_math_command(tmp_path):
    reference = tmp_path / "reference"
    (reference / "shared_math").mkdir(parents=True)
    base = tmp_path / "base"
    baseline = training_command(tmp_path, tmp_path / "old", "math", base, ["train"], ["val"], 42, 0)
    (reference / "shared_math/math_train_command.json").write_text(json.dumps(baseline))
    command, model = make_command(reference, tmp_path / "source", tmp_path / "output")
    actual = dict(item.split("=", 1) for item in command[5:])
    assert model == base
    for key, value in {
        "actor_rollout_ref.actor.self_distillation.group_reward_gate": "False",
        "actor_rollout_ref.actor.self_distillation.group_reward_weighting": "abs_advantage",
        "actor_rollout_ref.actor.self_distillation.gradient_mode": "direct",
        "actor_rollout_ref.actor.optim.lr": "1e-5",
        "actor_rollout_ref.actor.optim.lr_warmup_steps": "0",
        "actor_rollout_ref.rollout.n": "4",
        "data.train_max_samples": "3000",
        "data.max_response_length": "2048",
        "trainer.total_training_steps": "50",
        "+trainer.warmup_checkpoint_steps": "[50]",
    }.items():
        assert actual[key] == value
