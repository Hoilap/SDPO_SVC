"""Run full-parameter Math OPSD, merge its final model, and analyze update spectra."""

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


def make_command(reference, source, output):
    baseline = json.loads((reference / "shared_math/math_train_command.json").read_text())
    if baseline[1:5] != ["-m", "experiments.continual.warmup_ab_train", "--config-name", "sdpo"]:
        raise ValueError("Unexpected Math reference command")
    original = dict(item.split("=", 1) for item in baseline[5:])
    expected = {"data.train_max_samples": "3000", "data.train_batch_size": "32",
                "data.shuffle": "False", "data.seed": "42", "data.max_response_length": "2048",
                "actor_rollout_ref.actor.optim.lr": "1e-5",
                "actor_rollout_ref.actor.optim.lr_warmup_steps": "0",
                "trainer.total_training_steps": "93", "trainer.n_gpus_per_node": "4"}
    for key, value in expected.items():
        if original.get(key) != value:
            raise ValueError(f"Reference changed {key}: {original.get(key)}")
    changes = {
        "actor_rollout_ref.model.lora_rank": "0",
        "actor_rollout_ref.model.enable_gradient_checkpointing": "True",
        "actor_rollout_ref.rollout.n": "1",
        "actor_rollout_ref.actor.ppo_epochs": "1",
        "actor_rollout_ref.actor.self_distillation.alpha": "1.0",
        "actor_rollout_ref.actor.self_distillation.gradient_mode": "direct",
        "actor_rollout_ref.actor.self_distillation.full_logit_distillation": "True",
        "actor_rollout_ref.actor.self_distillation.distillation_topk": "null",
        "actor_rollout_ref.actor.self_distillation.distillation_add_tail": "False",
        "actor_rollout_ref.actor.self_distillation.teacher_regularization": "ema",
        "actor_rollout_ref.actor.self_distillation.teacher_update_rate": "1.0",
        "actor_rollout_ref.actor.self_distillation.is_clip": "null",
        "actor_rollout_ref.actor.self_distillation.mask_ratio": "0.0",
        "actor_rollout_ref.actor.self_distillation.include_environment_feedback": "False",
        "actor_rollout_ref.actor.use_kl_loss": "False",
        "actor_rollout_ref.actor.entropy_coeff": "0.0",
        "algorithm.use_kl_in_reward": "False",
        "algorithm.rollout_correction.rollout_is": "null",
        "algorithm.rollout_correction.rollout_rs": "null",
        "reward_model.enable": "False",
        "reward_model.use_reward_loop": "False",
        "reward_model.launch_reward_fn_async": "False",
        "custom_reward_function.path": str(source / "experiments/continual/opsd_train.py"),
        "custom_reward_function.name": "unused_score",
        "trainer.group_name": "opsd-full-math-reverse-kl",
        "trainer.experiment_name": "opsd-rkl-math-w0-seed42-n1",
        "trainer.default_local_dir": str(output / "checkpoints/math"),
    }
    actual = original | changes
    command = [sys.executable, "-m", "experiments.continual.opsd_train", "--config-name", "sdpo"]
    command.extend(f"{key}={value}" for key, value in actual.items())
    return command, Path(original["actor_rollout_ref.model.path"]), changes


def preflight(reference, source, output):
    from data.preflight_rl_dataset import validate_group
    from experiments.continual.math_warmup_ab import validate_model
    from experiments.continual.opsd_train import teacher_messages
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    import pyarrow.parquet as pq

    command, base, changes = make_command(reference, source, output)
    with initialize_config_dir(version_base=None, config_dir=str(source / "verl/trainer/config")):
        config = compose(config_name="sdpo", overrides=command[5:])
    actor = config.actor_rollout_ref.actor
    sd = actor.self_distillation
    assert actor.strategy in ("fsdp", "fsdp2") and config.actor_rollout_ref.model.lora_rank == 0
    assert sd.alpha == 1.0 and sd.full_logit_distillation and sd.distillation_topk is None
    assert sd.gradient_mode == "direct" and sd.teacher_update_rate == 1.0
    assert sd.is_clip is None and sd.mask_ratio == 0 and not sd.include_environment_feedback
    assert actor.ppo_epochs == 1 and actor.ppo_mini_batch_size == config.data.train_batch_size == 32
    assert config.actor_rollout_ref.rollout.n == 1
    assert config.algorithm.adv_estimator == "grpo"  # zero, unused placeholders; no extra generation
    assert config.algorithm.rollout_correction.rollout_is is None
    assert config.algorithm.rollout_correction.rollout_rs is None
    assert not config.reward_model.enable and not config.reward_model.use_reward_loop
    assert not config.reward_model.launch_reward_fn_async and not actor.use_kl_loss
    assert actor.entropy_coeff == 0 and not config.algorithm.use_kl_in_reward
    assert not config.trainer.val_before_train and config.trainer.test_freq == -1
    assert config.trainer.total_training_steps == 93 and config.trainer.warmup_checkpoint_steps == [93]
    validate_model(base)
    validate_group("OPSD Math training", list(map(Path, config.data.train_files)))
    checked = 0
    for name in config.data.train_files:
        table = pq.read_table(name, columns=["prompt", "reward_model"])
        for row in table.slice(0, max(0, 3000 - checked)).to_pylist():
            teacher_messages([row["prompt"]], [row["reward_model"]])
            checked += 1
        if checked >= 3000:
            break
    assert checked == 3000
    original = json.loads((reference / "study.json").read_text())
    for name in config.data.train_files:
        stat, expected = Path(name).stat(), original["input_file_stats"][name]
        assert stat.st_size == expected["size"] and stat.st_mtime_ns == expected["mtime_ns"], name
    print("OPSD PREFLIGHT PASSED: 3000 reference answers, full-parameter FSDP, n=1, "
          "full-vocabulary reverse KL, current-weight teacher, no environment/rejection", flush=True)
    return config, command, base, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    reference, source, output = (p.resolve() for p in (args.reference, args.source, args.output))
    config, command, base, changes = preflight(reference, source, output)
    if args.preflight_only:
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Submit training through Slurm")
    from omegaconf import OmegaConf
    output.mkdir(parents=True, exist_ok=False)
    (output / "wandb").mkdir()
    os.environ.update(TASK="math", EXPERIMENT="opsd-rkl-math-w0-seed42-n1",
                      WANDB_MODE="offline", WANDB_DIR=str(output / "wandb"))
    (output / "config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    write_json(output / "provenance.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "base": str(base), "reference": str(reference),
        "command": command, "changes_from_dense_reference": changes,
        "method": "answer-conditioned OPSD, exact full-vocabulary KL(student||stopgrad(teacher))",
        "teacher": "synchronized current student weights after each batch; EMA rate 1, no smoothing",
        "privileged_information": "dataset reward_model.ground_truth; final answer, not a reasoning trace",
        "environment_scoring": False, "rejection_sampling": False,
        "source_sha256": {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [source / "experiments/continual/opsd_train.py",
                                    source / "experiments/continual/opsd_math.py",
                                    source / "verl/trainer/ppo/core_algos.py",
                                    source / "verl/workers/actor/dp_actor.py",
                                    source / "verl/workers/fsdp_workers.py"]},
    })
    subprocess.run(command, cwd=source, check=True)
    checkpoint = output / "checkpoints/math/global_step_93/actor"
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    model = output / "hf_models/step_93"
    subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                    "--local_dir", str(checkpoint), "--target_dir", str(model)], cwd=source, check=True)
    from experiments.continual.math_warmup_ab import validate_model
    validate_model(model)
    write_json(output / "model_complete.json", {"model": str(model), "step": 93})
    spectrum = output / "spectra/opsd_math.json"
    subprocess.run([sys.executable, "-m", "experiments.continual.measure_delta_spectrum",
                    "--base", str(base), "--trained", str(model), "--device", "cuda:0",
                    "--output", str(spectrum)], cwd=source, check=True)
    comparisons = {
        "Dense JS (579948)": source.parents[2] / "reward_granularity/full_math_579948_20261111/sequence_js/spectra/dense_579948_math.json",
        "Seq JS (623736)": source.parents[2] / "reward_granularity/full_math_579948_20261111/sequence_js/spectra/sequence_math.json",
        "GRPO (122088, historical)": source.parents[2] / "reward_granularity/grpo_122088_math_spectrum/grpo_math.json",
        "OPSD reverse KL": spectrum,
    }
    analysis = [sys.executable, "-m", "experiments.continual.analyze_opsd_spectra", "--output", str(output / "analysis")]
    for label, path in comparisons.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        analysis.extend(["--spectrum", f"{label}={path}"])
    subprocess.run(analysis, cwd=source, check=True)
    write_json(output / "complete.json", {"job_id": os.environ["SLURM_JOB_ID"], "model": str(model),
                                           "spectrum": str(spectrum), "analysis": str(output / "analysis")})
    print("COMPLETE OPSD MATH AND COMPONENT ANALYSIS: " + str(output / "analysis"), flush=True)


if __name__ == "__main__":
    main()
