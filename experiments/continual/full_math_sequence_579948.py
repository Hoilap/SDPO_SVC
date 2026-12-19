"""Repeat 579948 Math with sequence-level JS feedback, then compare update spectra."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_command(reference, source, output):
    baseline = json.loads((reference / "shared_math/math_train_command.json").read_text())
    if len(baseline) < 5 or baseline[1:5] != ["-m", "experiments.continual.warmup_ab_train", "--config-name", "sdpo"]:
        raise ValueError("Unexpected 579948 training command")
    overrides = dict(item.split("=", 1) for item in baseline[5:])
    expected = {
        "actor_rollout_ref.actor.optim.lr": "1e-5",
        "actor_rollout_ref.actor.optim.lr_warmup_steps": "0",
        "trainer.total_training_steps": "93",
        "data.train_max_samples": "3000",
        "data.train_batch_size": "32",
        "data.shuffle": "False",
        "data.seed": "42",
        "data.max_response_length": "2048",
        "actor_rollout_ref.rollout.n": "4",
        "trainer.n_gpus_per_node": "4",
        "+trainer.warmup_checkpoint_steps": "[93]",
    }
    for key, value in expected.items():
        if overrides.get(key) != value:
            raise ValueError(f"579948 changed {key}: {overrides.get(key)}")
    model = overrides["actor_rollout_ref.model.path"]
    if overrides["actor_rollout_ref.actor.self_distillation.teacher_path"] != model:
        raise ValueError("579948 actor and teacher used different models")
    changes = {
        "actor_rollout_ref.model.enable_gradient_checkpointing": "True",
        "trainer.group_name": "full-math-js-579948",
        "trainer.experiment_name": "sequence-js-math-w0-seed42",
        "trainer.default_local_dir": str(output / "checkpoints/math"),
        "custom_reward_function.path": str(source / "verl/utils/reward_score/feedback/__init__.py"),
    }
    command = [sys.executable, *baseline[1:5], *[
        key + "=" + changes.get(key, value) for key, value in
        (item.split("=", 1) for item in baseline[5:])
    ]]
    command.extend(key + "=" + value for key, value in changes.items() if key not in overrides)
    command.extend([
        "actor_rollout_ref.actor.self_distillation.gradient_mode=sequence_pg",
        "actor_rollout_ref.actor.self_distillation.sequence_reward_reduction=mean",
    ])
    actual = dict(item.split("=", 1) for item in command[5:])
    for key, value in overrides.items():
        if key not in changes and actual[key] != value:
            raise ValueError(f"Unintended training override: {key}")
    if set(actual) - set(overrides) != (set(changes) - set(overrides)) | {
        "actor_rollout_ref.actor.self_distillation.gradient_mode",
        "actor_rollout_ref.actor.self_distillation.sequence_reward_reduction",
    }:
        raise ValueError("Unexpected new training overrides")
    return command, Path(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    reference, source, output = (p.resolve() for p in (args.reference, args.source, args.output))
    command, base = make_command(reference, source, output)

    from data.preflight_rl_dataset import validate_group
    from experiments.continual.math_warmup_ab import validate_model
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(version_base=None, config_dir=str(source / "verl/trainer/config")):
        config = compose(config_name="sdpo", overrides=command[5:])
    actor = config.actor_rollout_ref.actor
    assert config.actor_rollout_ref.model.enable_gradient_checkpointing is True
    assert config.actor_rollout_ref.model.lora_rank == 0
    assert actor.strategy in ("fsdp", "fsdp2")
    assert actor.optim.lr == 1e-5 and actor.optim.lr_warmup_steps == 0
    assert actor.optim.lr_scheduler_type == "constant"
    assert actor.self_distillation.gradient_mode == "sequence_pg"
    assert actor.self_distillation.sequence_reward_reduction == "mean"
    assert actor.self_distillation.full_logit_distillation
    assert actor.self_distillation.alpha == 0.5
    assert config.data.max_response_length == config.actor_rollout_ref.rollout.response_length == 2048
    assert config.trainer.total_training_steps == 93
    assert config.trainer.warmup_checkpoint_steps == [93]
    validate_model(base)
    validate_group("Math training", list(map(Path, config.data.train_files)))
    validate_group("Math evaluation", list(map(Path, config.data.val_files)))
    original = json.loads((reference / "study.json").read_text())
    for path, expected in original["input_file_stats"].items():
        stat = Path(path).stat()
        assert stat.st_size == expected["size"] and stat.st_mtime_ns == expected["mtime_ns"], path
    print("PREFLIGHT PASSED: 579948 overrides, full-parameter FSDP, source model, datasets", flush=True)
    if args.preflight_only:
        return

    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Submit through Slurm")
    output.mkdir(parents=True, exist_ok=False)
    (output / "wandb").mkdir()
    os.environ.update(TASK="math", EXPERIMENT="sequence-js-math-w0-seed42",
                      WANDB_MODE="offline", WANDB_DIR=str(output / "wandb"))
    (output / "config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    write_json(output / "provenance.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "reference_job_id": "579948",
        "reference": str(reference), "base": str(base), "command": command,
        "patched_source_sha256": {str(p.relative_to(source)): sha256(p) for p in [
            source / "verl/trainer/ppo/core_algos.py",
            source / "verl/workers/config/actor.py",
            source / "verl/trainer/config/actor/actor.yaml",
        ]},
    })
    subprocess.run(command, cwd=source, check=True)
    checkpoint = output / "checkpoints/math/global_step_93/actor"
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    model = output / "hf_models/step_93"
    subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                    "--local_dir", str(checkpoint), "--target_dir", str(model)], cwd=source, check=True)
    validate_model(model)
    write_json(output / "model_complete.json", {"model": str(model), "checkpoint": str(checkpoint), "step": 93})
    for trained, target in [
        (model, output / "spectra/sequence_math.json"),
        (reference / "shared_math/hf_models/01-math-raw", output / "spectra/dense_579948_math.json"),
    ]:
        subprocess.run([sys.executable, "-m", "experiments.continual.measure_delta_spectrum",
                        "--base", str(base), "--trained", str(trained),
                        "--device", "cuda:0", "--output", str(target)], cwd=source, check=True)
    subprocess.run([sys.executable, "-m", "experiments.continual.compare_reward_spectra",
                    "--dense", str(output / "spectra/dense_579948_math.json"),
                    "--sequence", str(output / "spectra/sequence_math.json"),
                    "--output-json", str(output / "comparison.json"),
                    "--output-md", str(output / "report.md")], cwd=source, check=True)
    write_json(output / "complete.json", {"job_id": os.environ["SLURM_JOB_ID"],
                                            "model": str(model), "comparison": str(output / "report.md")})
    print("COMPLETE FULL MATH SEQUENCE VS 579948: " + str(output / "report.md"), flush=True)


if __name__ == "__main__":
    main()
