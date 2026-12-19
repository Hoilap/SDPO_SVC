"""Continue job 678254 through Tool50 and Code20 with full-parameter Seq JS SDPO."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from collections import Counter


STEPS = {"tool": 50, "code": 20}
LEARNING_RATE = "1e-6"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def command(root, stage, model):
    manifest = read(root / "reference_study.json")
    baseline = read(root / "reference_train_command.json")
    settings = dict(item.split("=", 1) for item in baseline[5:])
    settings.update({
        "actor_rollout_ref.actor.self_distillation.gradient_mode": "sequence_pg",
        "actor_rollout_ref.actor.self_distillation.sequence_reward_reduction": "mean",
        "data.train_files": json.dumps(manifest["train"][stage]),
        "data.val_files": json.dumps(manifest["validation"][stage]),
        "data.shuffle": "True",
        "actor_rollout_ref.model.path": str(model),
        "actor_rollout_ref.model.lora_rank": "0",
        "actor_rollout_ref.model.enable_gradient_checkpointing": "True",
        "actor_rollout_ref.actor.self_distillation.teacher_path": str(model),
        "actor_rollout_ref.actor.policy_loss.loss_mode": "sdpo",
        "actor_rollout_ref.actor.optim.lr": LEARNING_RATE,
        "actor_rollout_ref.actor.optim.lr_warmup_steps": "0",
        "trainer.total_training_steps": str(STEPS[stage]),
        "trainer.save_freq": str(STEPS[stage]),
        "+trainer.warmup_checkpoint_steps": json.dumps([STEPS[stage]]),
        "trainer.max_actor_ckpt_to_keep": "1",
        "trainer.default_local_dir": str(root / "sdpo/checkpoints" / stage),
        "trainer.group_name": "seq-js-sdpo-678254-t50-c20",
        "trainer.experiment_name": "seq-js-sdpo-" + stage + str(STEPS[stage]),
        "custom_reward_function.path": str(root / "source/verl/utils/reward_score/feedback/__init__.py"),
    })
    return [sys.executable, *baseline[1:5], *(k + "=" + v for k, v in settings.items())]


def evaluation_command(root, model, name, val_files):
    # The 623736 evaluator uses an 8192-token response budget.
    return [
        sys.executable, str(root / "evaluate.py"), "--model", str(model),
        "--name", "full_test", "--output-root", str(root / "sdpo/evaluation" / name),
        "--agent-loop-workers", "2",
        "--scorer", str(root / "source/verl/utils/reward_score/feedback/__init__.py"),
        "--val-files", *val_files,
    ]


def evaluation_groups(val_files):
    # Both AIME files use data_source=math, so evaluate each in its own run.
    aime24, aime25, *remaining = val_files
    assert [Path(p).stem for p in (aime24, aime25)] == ["aime24", "aime25"]
    return {"aime24": [aime24], "aime25": [aime25], "other": remaining}


def preflight(root):
    import numpy as np
    import pyarrow.parquet as pq
    from data.preflight_rl_dataset import validate_group
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    source = root / "source"
    snapshot = read(root / "source_snapshot.json")
    method = "seq_js_sdpo"
    for name, checksum in snapshot["source_sha256"].items():
        assert digest(source / name) == checksum, name
    manifest = read(root / "reference_study.json")
    parent = read(root / "parent_complete.json")
    assert parent["job_id"] == "678254" and parent["stage_steps"] == {"math": 50, "science": 50}
    model = Path(parent["model"])
    validate_weights(model)
    stages = STEPS
    details = {}
    validated = set()
    for number, (stage, steps) in enumerate(stages.items(), 3):
        os.environ.update(TASK=stage, EXPERIMENT=f"seq-js-sdpo-{stage}{steps}")
        train, validation = manifest["train"][stage], manifest["validation"][stage]
        historical = "science" if stage == "tool" else "tool"
        assert not set(train) & set(validation)
        assert validation[:-1] == manifest["validation"][historical]
        assert len(set(validation)) == len(validation)
        for filename in set(train) | set(validation):
            stat = Path(filename).stat()
            assert dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) == manifest["input_file_stats"][filename], filename
        for kind, files in [("train", train), ("test", validation)]:
            if tuple(files) not in validated:
                validate_group(stage + " " + kind, list(map(Path, files)))
                validated.add(tuple(files))
        total = sum(pq.read_metadata(p).num_rows for p in train)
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
        assert actor.optim.lr == float(LEARNING_RATE) and actor.optim.lr_warmup_steps == 0
        assert actor.optim.lr_scheduler_type == "constant"
        assert actor.optim.optimizer == "AdamW"
        assert actor.optim.weight_decay == 0.01 and list(actor.optim.betas) == [0.9, 0.999]
        assert actor.optim.clip_grad == 1.0
        assert actor.ppo_mini_batch_size == config.data.train_batch_size == 32
        assert actor.ppo_micro_batch_size_per_gpu == 1 and actor.ppo_epochs == 1
        assert rollout.n == 4 and rollout.temperature == 1.0 and rollout.top_p == 1.0
        assert rollout.tensor_model_parallel_size == 2
        assert config.data.seed == 42 and config.data.shuffle
        assert config.data.train_max_samples == 3000
        assert config.data.max_prompt_length == config.data.max_response_length == 2048
        assert config.trainer.total_training_steps == steps
        expected_saves = [steps]
        assert list(config.trainer.warmup_checkpoint_steps) == expected_saves
        assert config.trainer.save_freq == steps
        assert config.trainer.max_actor_ckpt_to_keep == len(expected_saves)
        assert config.trainer.resume_mode == "disable"
        assert not config.trainer.val_before_train and config.trainer.test_freq == -1
        assert config.trainer.n_gpus_per_node == 4 and config.ray_kwargs.ray_init.num_cpus == 16
        sd = actor.self_distillation
        assert sd.teacher_path == str(model) and sd.teacher_init_alpha == 1.0
        assert sd.teacher_regularization == "ema" and sd.teacher_update_rate == 0.05
        assert sd.alpha == 0.5 and sd.distillation_topk == 100
        assert sd.full_logit_distillation and sd.distillation_add_tail and sd.dont_reprompt_on_self_success
        assert sd.gradient_mode == "sequence_pg" and sd.sequence_reward_reduction == "mean"
        assert not sd.get("group_reward_gate", False)
        assert sd.get("group_reward_weighting", "none") == "none"
        assert sd.include_environment_feedback and sd.environment_feedback_only_without_solution
        assert config.trainer.total_epochs == 1
        write(root / "audit" / (stage + "_train_command.json"), cmd)
        (root / "audit" / (stage + "_config.yaml")).write_text(OmegaConf.to_yaml(config, resolve=True))
        test_groups = {}
        for name, files in evaluation_groups(validation).items():
            counts = Counter()
            for filename in files:
                counts.update(pq.read_table(filename, columns=["data_source"])["data_source"].to_pylist())
            test_groups[name] = dict(counts)
        details[stage] = dict(
            steps=steps, initial_model=str(model), train_rows=total,
            retained_rows=manifest["selection"][stage]["retained_after_prompt_filter"],
            test_questions=sum(sum(counts.values()) for counts in test_groups.values()),
            test_groups=test_groups,
        )
        model = root / "sdpo/hf_models" / f"{number:02d}-{stage}-raw"
        print(
            f"CONFIG VERIFIED {stage}: {method}, full parameter, {steps} steps, lr={LEARNING_RATE}, warmup=0",
            flush=True,
        )
    plan = dict(method=method, full_parameter=True, stage_steps=stages,
                base_model=parent["model"], parent_job=parent["job_id"],
                stages=details, learning_rate=float(LEARNING_RATE),
                driver_sha256=digest(Path(__file__)), evaluator_sha256=digest(root / "evaluate.py"),
                snapshot_sha256=digest(root / "source_snapshot.json"),
                selection_audit="Reference selection and retained-length audit inherited; source, file stats and selected rows/indices verified")
    marker = root / "preflight_passed.json"
    if marker.exists():
        assert read(marker) == plan, "Prepared launch configuration changed"
    else:
        write(marker, plan)
    print(f"PREFLIGHT PASSED: {method}, stage steps {stages}", flush=True)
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
    for number, (stage, steps) in enumerate(plan["stage_steps"].items(), 3):
        cmd = command(root, stage, current)
        experiment_name = next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("trainer.experiment_name="))
        os.environ.update(TASK=stage, EXPERIMENT=experiment_name)
        validate_weights(current)
        assert cmd == read(root / "audit" / (stage + "_train_command.json"))
        write(output / (stage + "_train_command.json"), cmd)
        print(f"START TRAIN {stage}: {steps} steps; {plan['method']}; lr={LEARNING_RATE}; warmup=0", flush=True)
        subprocess.run(cmd, cwd=source, check=True)
        checkpoint = output / "checkpoints" / stage / f"global_step_{steps}/actor"
        model = output / "hf_models" / f"{number:02d}-{stage}-raw"
        subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                        "--local_dir", str(checkpoint), "--target_dir", str(model)], cwd=source, check=True)
        validate_weights(model)
        write(output / (stage + "_export_complete.json"), dict(model=str(model), step=steps))
        metrics_by_group = {}
        for name, files in evaluation_groups(manifest["validation"][stage]).items():
            target = f"{number:02d}-{stage}/{name}"
            subprocess.run(evaluation_command(root, model, target, files), cwd=source, check=True)
            metrics = output / "evaluation" / target / "full_test/0.metrics.json"
            result = read(metrics)
            expected = plan["stages"][stage]["test_groups"][name]
            assert result["questions_by_source"] == expected
            assert result["num_questions"] == sum(expected.values())
            assert result["num_samples"] == result["num_questions"] * 8
            assert all(any(key.startswith(f"val-core/{data_source}/") and key.endswith("/mean@8")
                           for key in result["metrics"]) for data_source in expected)
            assert result["evaluation_kind"] == "test" and result["sampling_fraction"] == 1.0
            metrics_by_group[name] = str(metrics)
        write(output / (stage + "_complete.json"), dict(model=str(model), step=steps, metrics=metrics_by_group))
        current = model
        print("BOUNDARY COMPLETE " + stage, flush=True)
    write(output / "complete.json", dict(job_id=os.environ["SLURM_JOB_ID"], model=str(current),
                                        stage_steps=plan["stage_steps"], parent_job=plan["parent_job"]))
    print(f"COMPLETE {plan['method']}, stage steps {plan['stage_steps']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    root = args.study_root.resolve()
    sys.path.insert(0, str(root / "source"))
    plan = preflight(root)
    if not args.preflight_only:
        run(root, plan)
