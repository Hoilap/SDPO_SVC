"""Continue job 668499 with Science50 -> Tool50 -> Code20 using its frozen source."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


STEPS = {"science": 50, "tool": 50, "code": 20}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_parent(parent):
    spec = importlib.util.spec_from_file_location("math_driver", parent / "grpo_math50_lr1e6.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


def command(parent, root, stage, model):
    manifest = read(parent / "reference_study.json")
    baseline = read(parent / "audit/train_command.json")
    assert baseline[1:5] == ["-m", "experiments.continual.warmup_ab_train", "--config-name", "sdpo"]
    original = dict(item.split("=", 1) for item in baseline[5:])
    changes = {
        "data.train_files": json.dumps(manifest["train"][stage]),
        "data.val_files": json.dumps(manifest["validation"][stage]),
        "data.shuffle": "True",
        "actor_rollout_ref.model.path": str(model),
        # Inactive under vanilla GRPO, kept aligned with the stage's initialization.
        "actor_rollout_ref.actor.self_distillation.teacher_path": str(model),
        "trainer.total_training_steps": str(STEPS[stage]),
        "+trainer.warmup_checkpoint_steps": json.dumps([STEPS[stage]]),
        "trainer.default_local_dir": str(root / "grpo/checkpoints" / stage),
        "trainer.group_name": "grpo-tail668499-lr1e6-w0",
        "trainer.experiment_name": "grpo-tail668499-" + stage + str(STEPS[stage]),
    }
    actual = original | changes
    return [sys.executable, *baseline[1:5], *(key + "=" + value for key, value in actual.items())]


def preflight(parent, root):
    import numpy as np
    import pyarrow.parquet as pq
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    source = parent / "source"
    manifest = read(parent / "reference_study.json")
    snapshot = read(parent / "source_snapshot.json")["source_sha256"]
    critical = ["experiments/continual/warmup_ab_train.py", "experiments/continual/warmup_ab_evaluate.py",
                "verl/trainer/ppo/ray_trainer.py", "verl/utils/dataset/rl_dataset.py",
                "verl/workers/actor/dp_actor.py", "verl/trainer/config/sdpo.yaml",
                "verl/trainer/config/user.yaml", "verl/utils/reward_score/feedback/__init__.py"]
    for relative in critical:
        assert digest(source / relative) == snapshot[relative], "Frozen source changed: " + relative
    evaluator = parent / "a_group_four_stage_evaluate.py"
    assert evaluator.is_file()
    evaluation_source = (source / "experiments/continual/warmup_ab_evaluate.py").read_text()
    assert "default=8192" in evaluation_source or "data.max_response_length=8192" in evaluation_source
    initial = parent / "grpo/hf_models/01-math-raw"
    current = initial
    details = {}
    for number, (stage, steps) in enumerate(STEPS.items(), 2):
        train, validation = manifest["train"][stage], manifest["validation"][stage]
        assert not set(train) & set(validation)
        counts = {}
        for filename in set(train) | set(validation):
            stat = Path(filename).stat()
            expected = manifest["input_file_stats"][filename]
            assert dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) == expected, filename
            parquet = pq.ParquetFile(filename)
            assert {"prompt", "data_source", "reward_model"} <= set(parquet.schema_arrow.names), filename
            counts[filename] = parquet.metadata.num_rows
        selection = manifest["selection"][stage]
        total = sum(counts[name] for name in train)
        indices = np.random.default_rng(42).choice(total, size=3000, replace=False)
        assert hashlib.sha256(json.dumps(indices.tolist()).encode()).hexdigest() == selection["indices_sha256"]
        assert selection["retained_after_prompt_filter"] // 32 >= steps
        cmd = command(parent, root, stage, current)
        with initialize_config_dir(version_base=None, config_dir=str(source / "verl/trainer/config")):
            config = compose(config_name="sdpo", overrides=cmd[5:])
        actor, rollout = config.actor_rollout_ref.actor, config.actor_rollout_ref.rollout
        assert actor.policy_loss.loss_mode == "vanilla" and config.algorithm.adv_estimator == "grpo"
        assert not config.algorithm.norm_adv_by_std_in_grpo
        assert not actor.use_kl_loss and not config.algorithm.use_kl_in_reward
        assert config.actor_rollout_ref.model.lora_rank == 0
        assert actor.optim.lr == 1e-6 and actor.optim.lr_warmup_steps == 0
        assert actor.optim.lr_scheduler_type == "constant"
        assert actor.ppo_mini_batch_size == config.data.train_batch_size == 32
        assert actor.ppo_micro_batch_size_per_gpu == 1 and rollout.n == 4
        assert rollout.tensor_model_parallel_size == 2
        assert config.data.seed == 42 and config.data.shuffle
        assert config.data.train_max_samples == 3000
        assert config.data.max_prompt_length == config.data.max_response_length == 2048
        assert config.trainer.total_training_steps == steps
        assert config.trainer.warmup_checkpoint_steps == [steps]
        assert config.trainer.resume_mode == "disable"
        assert not config.trainer.val_before_train and config.trainer.test_freq == -1
        assert config.trainer.n_gpus_per_node == 4 and config.ray_kwargs.ray_init.num_cpus == 16
        write(root / "audit" / (stage + "_train_command.json"), cmd)
        (root / "audit" / (stage + "_config.yaml")).write_text(OmegaConf.to_yaml(config, resolve=True))
        details[stage] = dict(steps=steps, initial_model=str(current), train_rows=total,
                              selected_rows=3000, retained_rows=selection["retained_after_prompt_filter"],
                              indices_sha256=selection["indices_sha256"],
                              test_questions=sum(counts[name] for name in validation))
        current = root / "grpo/hf_models" / f"{number:02d}-{stage}-raw"
        print(f"PREFLIGHT {stage}: steps={steps}, lr=1e-6, warmup=0, GRPO; data verified", flush=True)
    result = dict(parent_job=668499, parent=str(parent), source=str(source), stage_steps=STEPS,
                  initial_model=str(initial), stages=details, driver_sha256=digest(Path(__file__)),
                  evaluator_sha256=digest(evaluator), snapshot_sha256=digest(parent / "source_snapshot.json"),
                  note="Selection and filtering audit inherited; input stats and critical frozen source verified.")
    marker = root / "preflight_passed.json"
    if marker.exists():
        assert read(marker) == result, "Prepared launch configuration changed"
    else:
        write(marker, result)
    print("PREFLIGHT PASSED: Science50 -> Tool50 -> Code20; dependency afterok:668499", flush=True)
    return result


def run(parent, root, plan):
    assert os.environ.get("SLURM_JOB_ID"), "Submit through Slurm"
    assert int(os.environ["SLURM_CPUS_PER_TASK"]) == 16
    assert int(os.environ["SLURM_GPUS_ON_NODE"]) == 4
    complete = read(parent / "grpo/complete.json")
    assert str(complete["job_id"]) == "668499" and complete["steps"] == 50
    current = Path(plan["initial_model"])
    assert Path(complete["model"]) == current
    driver = load_parent(parent)
    driver.validate_weights(current)
    source = parent / "source"
    manifest = read(parent / "reference_study.json")
    output = root / "grpo"
    output.mkdir(exist_ok=False)
    (output / "wandb").mkdir()
    os.environ.update(WANDB_MODE="offline", WANDB_DIR=str(output / "wandb"))
    write(output / "provenance.json", dict(job_id=os.environ["SLURM_JOB_ID"], plan=plan))
    for number, (stage, steps) in enumerate(STEPS.items(), 2):
        os.environ.update(TASK=stage, EXPERIMENT="grpo-tail668499-" + stage + str(steps))
        cmd = command(parent, root, stage, current)
        assert cmd == read(root / "audit" / (stage + "_train_command.json"))
        write(output / (stage + "_train_command.json"), cmd)
        print(f"START TRAIN {stage}: {steps} steps; lr=1e-6; warmup=0", flush=True)
        subprocess.run(cmd, cwd=source, check=True)
        checkpoint = output / "checkpoints" / stage / f"global_step_{steps}/actor"
        model = output / "hf_models" / f"{number:02d}-{stage}-raw"
        subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                        "--local_dir", str(checkpoint), "--target_dir", str(model)], cwd=source, check=True)
        driver.validate_weights(model)
        write(output / (stage + "_model_complete.json"), dict(model=str(model), steps=steps))
        subprocess.run([sys.executable, str(parent / "a_group_four_stage_evaluate.py"),
                        "--model", str(model), "--name", f"{number:02d}-{stage}",
                        "--output-root", str(output / "evaluation"), "--agent-loop-workers", "2",
                        "--scorer", str(source / "verl/utils/reward_score/feedback/__init__.py"),
                        "--val-files", *manifest["validation"][stage]], cwd=source, check=True)
        metrics = output / "evaluation" / f"{number:02d}-{stage}/0.metrics.json"
        result = read(metrics)
        assert result["num_questions"] == plan["stages"][stage]["test_questions"]
        assert result["num_samples"] == result["num_questions"] * 8
        assert result["evaluation_kind"] == "test" and result["sampling_fraction"] == 1.0
        write(output / (stage + "_complete.json"), dict(model=str(model), steps=steps, metrics=str(metrics)))
        current = model
        print("BOUNDARY COMPLETE " + stage, flush=True)
    write(output / "complete.json", dict(job_id=os.environ["SLURM_JOB_ID"], model=str(current), stage_steps=STEPS))
    print("COMPLETE GRPO TAIL 668499", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    parent, root = args.parent.resolve(), args.study_root.resolve()
    sys.path.insert(0, str(parent / "source"))
    plan = preflight(parent, root)
    if not args.preflight_only:
        run(parent, root, plan)
