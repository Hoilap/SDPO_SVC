"""Isolated standard full-parameter SDPO curriculum: Math50/Science50/Tool50/Code20."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys


STEPS = {"math": 50, "science": 50, "tool": 50, "code": 20}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def learning_rate(root):
    settings = root / "run_settings.json"
    value = read(settings)["learning_rate"] if settings.exists() else "1e-5"
    assert value in ("1e-5", "1e-6"), value
    return value


def validate_weights(model):
    assert (model / "config.json").is_file(), model
    index = model / "model.safetensors.index.json"
    names = (set(read(index)["weight_map"].values()) if index.exists()
             else {p.name for p in model.glob("*.safetensors")})
    assert names, model
    for name in names:
        path = model / name
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            assert 0 < length < 100_000_000, path
            header = json.loads(stream.read(length))
        offsets = sorted(v["data_offsets"] for k, v in header.items() if k != "__metadata__")
        assert offsets and offsets[0][0] == 0, path
        assert all(a[1] == b[0] for a, b in zip(offsets, offsets[1:])), path
        assert offsets[-1][1] + 8 + length == path.stat().st_size, path


def prepare(reference, root):
    assert not (root / "source").exists(), "Source snapshot already prepared"
    manifest = read(reference / "reference_study.json")
    original_source = reference / "source"
    expected = read(reference / "source_snapshot.json")["source_sha256"]
    for name, checksum in expected.items():
        assert digest(original_source / name) == checksum, name
    source = root / "source"
    shutil.copytree(original_source, source,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
    baseline_path = reference / "reference_train_command.json"
    if not baseline_path.exists():
        baseline_path = Path(manifest["parent_study"]) / "shared_math/math_train_command.json"
    baseline = read(baseline_path)
    assert baseline[1:5] == ["-m", "experiments.continual.warmup_ab_train", "--config-name", "sdpo"]
    original = dict(item.split("=", 1) for item in baseline[5:])
    assert original["actor_rollout_ref.actor.optim.lr"] == "1e-5"
    write(root / "reference_study.json", manifest)
    write(root / "reference_train_command.json", baseline)
    evaluator = reference / "evaluate.py"
    if not evaluator.exists():
        evaluator = reference / "a_group_four_stage_evaluate.py"
    shutil.copy2(evaluator, root / "evaluate.py")
    hashes = {str(p.relative_to(source)): digest(p) for p in sorted(source.rglob("*"))
              if p.is_file() and p.suffix != ".pyc" and "__pycache__" not in p.parts}
    write(root / "source_snapshot.json", dict(copied_from=str(original_source), source_sha256=hashes))
    print("PREPARED isolated source snapshot and reference data audit", flush=True)


def command(root, stage, model):
    manifest = read(root / "reference_study.json")
    baseline = read(root / "reference_train_command.json")
    settings = dict(item.split("=", 1) for item in baseline[5:])
    settings.update({
        "data.train_files": json.dumps(manifest["train"][stage]),
        "data.val_files": json.dumps(manifest["validation"][stage]),
        "data.shuffle": str(stage != "math"),
        "actor_rollout_ref.model.path": str(model),
        "actor_rollout_ref.model.lora_rank": "0",
        "actor_rollout_ref.model.enable_gradient_checkpointing": "True",
        "actor_rollout_ref.actor.self_distillation.teacher_path": str(model),
        "actor_rollout_ref.actor.policy_loss.loss_mode": "sdpo",
        "actor_rollout_ref.actor.optim.lr": learning_rate(root),
        "actor_rollout_ref.actor.optim.lr_warmup_steps": "0",
        "trainer.total_training_steps": str(STEPS[stage]),
        "trainer.save_freq": str(10 if stage == "math" else STEPS[stage]),
        "+trainer.warmup_checkpoint_steps": json.dumps([10, 20, 30, 40, 50] if stage == "math" else [STEPS[stage]]),
        "trainer.max_actor_ckpt_to_keep": str(5 if stage == "math" else 1),
        "trainer.default_local_dir": str(root / "sdpo/checkpoints" / stage),
        "trainer.group_name": "sdpo-full-m50-s50-t50-c20-lr" + learning_rate(root),
        "trainer.experiment_name": "sdpo-full-lr" + learning_rate(root) + "-" + stage + str(STEPS[stage]),
        "custom_reward_function.path": str(root / "source/verl/utils/reward_score/feedback/__init__.py"),
    })
    return [sys.executable, *baseline[1:5], *(k + "=" + v for k, v in settings.items())]


def preflight(root):
    import numpy as np
    import pyarrow.parquet as pq
    from data.preflight_rl_dataset import validate_group
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    source = root / "source"
    snapshot = read(root / "source_snapshot.json")
    for name, checksum in snapshot["source_sha256"].items():
        assert digest(source / name) == checksum, name
    manifest = read(root / "reference_study.json")
    model = Path(manifest["base_model"])
    validate_weights(model)
    details = {}
    validated = set()
    for number, (stage, steps) in enumerate(STEPS.items(), 1):
        train, validation = manifest["train"][stage], manifest["validation"][stage]
        assert not set(train) & set(validation)
        for filename in set(train) | set(validation):
            stat = Path(filename).stat()
            assert dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) == manifest["input_file_stats"][filename], filename
        for kind, files in [("train", train), ("test", validation)]:
            if tuple(files) not in validated:
                validate_group(stage + " " + kind, list(map(Path, files)))
                validated.add(tuple(files))
        total = sum(pq.read_metadata(p).num_rows for p in train)
        if stage == "math":
            rows = next(pq.ParquetFile(train[0]).iter_batches(batch_size=3000)).to_pylist()
            assert hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest() == manifest["selection"][stage]["first_3000_sha256"]
        else:
            indices = np.random.default_rng(42).choice(total, size=3000, replace=False)
            assert hashlib.sha256(json.dumps(indices.tolist()).encode()).hexdigest() == manifest["selection"][stage]["indices_sha256"]
        assert manifest["selection"][stage]["retained_after_prompt_filter"] // 32 >= steps
        cmd = command(root, stage, model)
        with initialize_config_dir(version_base=None, config_dir=str(source / "verl/trainer/config")):
            config = compose(config_name="sdpo", overrides=cmd[5:])
        actor, rollout = config.actor_rollout_ref.actor, config.actor_rollout_ref.rollout
        assert actor.policy_loss.loss_mode == "sdpo"
        assert config.actor_rollout_ref.model.lora_rank == 0
        assert actor.strategy == "fsdp" and config.actor_rollout_ref.model.enable_gradient_checkpointing
        assert actor.optim.lr == float(learning_rate(root)) and actor.optim.lr_warmup_steps == 0
        assert actor.optim.lr_scheduler_type == "constant" and actor.optim.optimizer == "AdamW"
        assert actor.optim.weight_decay == 0.01 and list(actor.optim.betas) == [0.9, 0.999]
        assert actor.optim.clip_grad == 1.0
        assert actor.ppo_mini_batch_size == config.data.train_batch_size == 32
        assert actor.ppo_micro_batch_size_per_gpu == 1 and actor.ppo_epochs == 1
        assert rollout.n == 4 and rollout.temperature == 1.0 and rollout.top_p == 1.0
        assert rollout.tensor_model_parallel_size == 2
        assert config.data.seed == 42 and config.data.shuffle == (stage != "math")
        assert config.data.train_max_samples == 3000
        assert config.data.max_prompt_length == config.data.max_response_length == 2048
        assert config.trainer.total_training_steps == steps
        expected_saves = [10, 20, 30, 40, 50] if stage == "math" else [steps]
        assert list(config.trainer.warmup_checkpoint_steps) == expected_saves
        assert config.trainer.save_freq == (10 if stage == "math" else steps)
        assert config.trainer.max_actor_ckpt_to_keep == len(expected_saves)
        assert config.trainer.resume_mode == "disable"
        assert not config.trainer.val_before_train and config.trainer.test_freq == -1
        assert config.trainer.n_gpus_per_node == 4 and config.ray_kwargs.ray_init.num_cpus == 16
        sd = actor.self_distillation
        assert sd.teacher_path == str(model) and sd.teacher_init_alpha == 1.0
        assert sd.teacher_regularization == "ema" and sd.teacher_update_rate == 0.05
        assert sd.alpha == 0.5 and sd.distillation_topk == 100
        assert sd.full_logit_distillation and sd.distillation_add_tail and sd.dont_reprompt_on_self_success
        for key in ("gradient_mode", "group_reward_weighting", "group_reward_gate"):
            assert not hasattr(sd, key), "Unexpected experimental SDPO variant: " + key
        write(root / "audit" / (stage + "_train_command.json"), cmd)
        (root / "audit" / (stage + "_config.yaml")).write_text(OmegaConf.to_yaml(config, resolve=True))
        details[stage] = dict(steps=steps, initial_model=str(model), train_rows=total,
                             test_questions=sum(pq.read_metadata(p).num_rows for p in validation))
        model = root / "sdpo/hf_models" / f"{number:02d}-{stage}-raw"
        print(f"CONFIG VERIFIED {stage}: standard SDPO, full parameter, {steps} steps, lr={learning_rate(root)}, warmup=0", flush=True)
    plan = dict(method="standard_sdpo", full_parameter=True, stage_steps=STEPS,
                base_model=manifest["base_model"], stages=details, learning_rate=float(learning_rate(root)),
                driver_sha256=digest(Path(__file__)), evaluator_sha256=digest(root / "evaluate.py"),
                snapshot_sha256=digest(root / "source_snapshot.json"),
                selection_audit="Reference selection and retained-length audit inherited; source, file stats and selected rows/indices verified")
    marker = root / "preflight_passed.json"
    if marker.exists():
        assert read(marker) == plan, "Prepared launch configuration changed"
    else:
        write(marker, plan)
    print("PREFLIGHT PASSED: SDPO full parameter 50/50/50/20", flush=True)
    return plan


def run(root, plan):
    assert os.environ.get("SLURM_JOB_ID"), "Submit through Slurm"
    assert int(os.environ["SLURM_CPUS_PER_TASK"]) == 16
    assert int(os.environ["SLURM_GPUS_ON_NODE"]) == 4
    with (root / "started.json").open("x") as stream:
        json.dump(dict(job_id=os.environ["SLURM_JOB_ID"], plan=plan), stream)
    source, output = root / "source", root / "sdpo"
    output.mkdir(exist_ok=False)
    (output / "wandb").mkdir()
    os.environ.update(WANDB_MODE="offline", WANDB_DIR=str(output / "wandb"))
    write(output / "provenance.json", dict(job_id=os.environ["SLURM_JOB_ID"], plan=plan))
    manifest = read(root / "reference_study.json")
    current = Path(plan["base_model"])
    for number, (stage, steps) in enumerate(STEPS.items(), 1):
        os.environ.update(TASK=stage, EXPERIMENT="sdpo-full-lr" + learning_rate(root) + "-" + stage + str(steps))
        validate_weights(current)
        cmd = command(root, stage, current)
        assert cmd == read(root / "audit" / (stage + "_train_command.json"))
        write(output / (stage + "_train_command.json"), cmd)
        print(f"START TRAIN {stage}: {steps} steps; full parameter SDPO; lr={learning_rate(root)}; warmup=0", flush=True)
        subprocess.run(cmd, cwd=source, check=True)
        checkpoint = output / "checkpoints" / stage / f"global_step_{steps}/actor"
        model = output / "hf_models" / f"{number:02d}-{stage}-raw"
        subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                        "--local_dir", str(checkpoint), "--target_dir", str(model)], cwd=source, check=True)
        validate_weights(model)
        write(output / (stage + "_export_complete.json"), dict(model=str(model), step=steps))
        subprocess.run([sys.executable, str(root / "evaluate.py"), "--model", str(model),
                        "--name", f"{number:02d}-{stage}", "--output-root", str(output / "evaluation"),
                        "--agent-loop-workers", "2", "--max-response-length", "8192",
                        "--scorer", str(source / "verl/utils/reward_score/feedback/__init__.py"),
                        "--val-files", *manifest["validation"][stage]], cwd=source, check=True)
        metrics = output / "evaluation" / f"{number:02d}-{stage}/0.metrics.json"
        result = read(metrics)
        assert result["num_questions"] == plan["stages"][stage]["test_questions"]
        assert result["num_samples"] == result["num_questions"] * 8
        assert result["evaluation_kind"] == "test" and result["sampling_fraction"] == 1.0
        write(output / (stage + "_complete.json"), dict(model=str(model), step=steps, metrics=str(metrics)))
        current = model
        print("BOUNDARY COMPLETE " + stage, flush=True)
    write(output / "complete.json", dict(job_id=os.environ["SLURM_JOB_ID"], model=str(current), stage_steps=STEPS))
    print("COMPLETE SDPO FULL 50/50/50/20", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    root = args.study_root.resolve()
    if args.prepare:
        assert args.preflight_only and args.reference
        prepare(args.reference.resolve(), root)
    sys.path.insert(0, str(root / "source"))
    plan = preflight(root)
    if not args.preflight_only:
        run(root, plan)
