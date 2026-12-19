"""50-step Math-only SDPO: normalized nonnegative reward weights, without group gating."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from experiments.continual.full_math_sequence_579948 import make_command as reference_command
from experiments.continual.full_math_sequence_579948 import sha256, write_json


def make_command(reference, source, output):
    command, base = reference_command(reference, source, output)
    overrides = dict(item.split("=", 1) for item in command[5:])
    overrides.update(
        {
            "trainer.group_name": "math-group-weight-only",
            "trainer.experiment_name": "dense-js-absadv-no-gate-w0-seed42",
            "trainer.total_training_steps": "50",
            "+trainer.warmup_checkpoint_steps": "[50]",
            "actor_rollout_ref.actor.self_distillation.gradient_mode": "direct",
            "actor_rollout_ref.actor.self_distillation.group_reward_gate": "False",
            "actor_rollout_ref.actor.self_distillation.group_reward_weighting": "abs_advantage",
            "actor_rollout_ref.actor.self_distillation.group_reward_epsilon": "1e-6",
        }
    )
    return [*command[:5], *(key + "=" + value for key, value in overrides.items())], base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    reference, source, output = (p.resolve() for p in (args.reference, args.source, args.output))
    command, base = make_command(reference, source, output)
    if args.dry_run:
        print(json.dumps(dict(command=command, base=str(base)), indent=2))
        return

    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from data.preflight_rl_dataset import validate_group
    from experiments.continual.math_warmup_ab import validate_model
    from verl.trainer.ppo.sdpo_group import compute_sdpo_group_weights

    with initialize_config_dir(version_base=None, config_dir=str(source / "verl/trainer/config")):
        config = compose(config_name="sdpo", overrides=command[5:])
    actor = config.actor_rollout_ref.actor
    sd = actor.self_distillation
    assert actor.policy_loss.loss_mode == "sdpo" and actor.strategy in ("fsdp", "fsdp2")
    assert config.actor_rollout_ref.model.lora_rank == 0
    assert config.actor_rollout_ref.model.enable_gradient_checkpointing
    assert sd.gradient_mode == "direct" and sd.group_reward_gate is False
    assert sd.group_reward_weighting == "abs_advantage"
    assert sd.full_logit_distillation and sd.alpha == 0.5 and sd.distillation_topk == 100
    assert actor.optim.lr == 1e-5 and actor.optim.lr_warmup_steps == 0
    assert actor.optim.lr_scheduler_type == "constant"
    assert config.trainer.total_training_steps == 50 and config.trainer.warmup_checkpoint_steps == [50]
    assert config.data.train_max_samples == 3000 and config.data.train_batch_size == 32
    assert config.data.seed == 42 and config.data.shuffle is False
    assert config.actor_rollout_ref.rollout.n == 4
    assert config.data.max_response_length == config.actor_rollout_ref.rollout.response_length == 2048
    assert actor.self_distillation.teacher_path == str(base)
    # Prove "no gate" on the actual deployment, including uniform-reward fallback.
    for rewards, expected in [
        ([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]),
        ([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
        ([0.0, 0.0, 0.0, 1.0], [2 / 3, 2 / 3, 2 / 3, 2.0]),
    ]:
        weights, _, _ = compute_sdpo_group_weights(
            torch.tensor(rewards).unsqueeze(-1),
            ["probe"] * 4,
            torch.ones(4, dtype=torch.bool),
            gate=False,
            weighting="abs_advantage",
            epsilon=sd.group_reward_epsilon,
        )
        torch.testing.assert_close(weights, torch.tensor(expected))
    validate_model(base)
    train = list(map(Path, config.data.train_files))
    validation = list(map(Path, config.data.val_files))
    validate_group("Math training", train)
    validate_group("Math evaluation", validation)
    original_stats = json.loads((reference / "study.json").read_text())["input_file_stats"]
    stats = {}
    for path in train + validation:
        stat = path.stat()
        stats[str(path)] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if str(path) in original_stats:
            assert stats[str(path)] == original_stats[str(path)], "Input changed: " + str(path)
    print(
        "PREFLIGHT PASSED: Math only, direct JS, group_reward_gate=False, abs_advantage; "
        "uniform reward groups retain weight 1; 50 steps; reference 579948 datasets and other settings",
        flush=True,
    )
    if args.preflight_only:
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Submit through Slurm")
    output.mkdir(parents=True, exist_ok=False)
    (output / "wandb").mkdir()
    os.environ.update(
        TASK="math", EXPERIMENT="math-group-weight-only", WANDB_MODE="offline", WANDB_DIR=str(output / "wandb")
    )
    (output / "config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    patched = [
        "verl/trainer/ppo/sdpo_group.py",
        "verl/trainer/ppo/core_algos.py",
        "verl/trainer/ppo/ray_trainer.py",
        "verl/workers/actor/dp_actor.py",
        "verl/workers/config/actor.py",
        "verl/trainer/config/actor/actor.yaml",
        "experiments/continual/sdpo_group_math.py",
    ]
    write_json(
        output / "provenance.json",
        dict(
            job_id=os.environ["SLURM_JOB_ID"],
            reference_job_id="579948",
            command=command,
            base=str(base),
            reference=str(reference),
            input_file_stats=stats,
            data_sha256={str(p): sha256(p) for p in train + validation},
            source_sha256={p: sha256(source / p) for p in patched},
            weighting="abs_advantage",
            group_reward_gate=False,
            zero_relative_signal="uniform eligible weights = 1; original teacher mask remains active",
        ),
    )
    subprocess.run(command, cwd=source, check=True)
    checkpoint = output / "checkpoints/math/global_step_50/actor"
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    model = output / "hf_models/step_50"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "verl.model_merger",
            "merge",
            "--backend",
            "fsdp",
            "--local_dir",
            str(checkpoint),
            "--target_dir",
            str(model),
        ],
        cwd=source,
        check=True,
    )
    validate_model(model)
    write_json(output / "model_complete.json", dict(model=str(model), step=50))
    # Evaluate the full Math benchmark with the same 8192-token, mean@8 protocol.
    subprocess.run(
        [
            sys.executable,
            str(source / "experiments/continual/warmup_ab_evaluate.py"),
            "--model",
            str(model),
            "--name",
            "after_math",
            "--val-files",
            *map(str, validation),
            "--output-root",
            str(output / "evaluation"),
            "--agent-loop-workers",
            "2",
            # Both the legacy frozen evaluator and current evaluator use 8192
            # by default; the legacy parser does not accept this as an option.
            "--scorer",
            str(source / "verl/utils/reward_score/feedback/__init__.py"),
        ],
        cwd=source,
        check=True,
    )
    write_json(
        output / "complete.json",
        dict(
            job_id=os.environ["SLURM_JOB_ID"],
            model=str(model),
            evaluation=str(output / "evaluation/after_math/0.metrics.json"),
        ),
    )
    print("COMPLETE MATH NORMALIZED WEIGHTS WITHOUT GROUP GATE: " + str(output), flush=True)


if __name__ == "__main__":
    main()
