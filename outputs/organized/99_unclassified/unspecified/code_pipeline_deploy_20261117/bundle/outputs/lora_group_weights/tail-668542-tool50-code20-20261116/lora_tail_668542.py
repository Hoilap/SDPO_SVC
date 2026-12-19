"""Continue frozen job 668542 through Tool50 and Code20 with fresh LoRA adapters."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


STEPS = {"tool": 50, "code": 20}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(baseline, root, stage, model, manifest):
    assert baseline[1:5] == ["-m", "experiments.continual.lora_sdpo_train", "--config-name", "sdpo"]
    overrides = dict(item.split("=", 1) for item in baseline[5:])
    overrides.update({
        "data.train_files": json.dumps(manifest["train"][stage]),
        "data.val_files": json.dumps(manifest["validation"][stage]),
        "data.shuffle": "True",
        "actor_rollout_ref.model.path": str(model),
        "actor_rollout_ref.actor.self_distillation.teacher_path": str(model),
        "trainer.total_training_steps": str(STEPS[stage]),
        "trainer.save_freq": str(STEPS[stage]),
        "+trainer.warmup_checkpoint_steps": json.dumps([STEPS[stage]]),
        "trainer.default_local_dir": str(root / "checkpoints" / stage),
        "trainer.group_name": "lora-absadv-668542-tool50-code20",
        "trainer.experiment_name": "lora-absadv-no-gate-w0-" + stage,
    })
    return [sys.executable, *baseline[1:5], *(k + "=" + v for k, v in overrides.items())]


def preflight(parent, root, reference):
    from data.preflight_rl_dataset import validate_group
    from experiments.continual.math_warmup_ab import validate_model
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    import pyarrow.parquet as pq

    source = parent / "source"
    assert str(read(parent / "run/complete.json")["job_id"]) == "668542"
    initial = parent / "run/hf_models/02-science-raw"
    validate_model(initial)
    baseline = read(parent / "run/training_complete.json")["stages"][-1]["command"]
    manifest = read(reference)
    assert manifest["validation"]["science"] == read(parent / "manifest.json")["validation"]["science"]
    prior = read(parent / "run/preflight.json")
    critical = ["experiments/continual/lora_sdpo_train.py", "experiments/continual/lora_worker_patch.py",
                "experiments/continual/lora_export.py", "experiments/continual/warmup_ab_evaluate.py",
                "verl/trainer/ppo/ray_trainer.py", "verl/workers/actor/dp_actor.py",
                "verl/trainer/ppo/sdpo_group.py", "verl/utils/dataset/rl_dataset.py",
                "verl/utils/reward_score/feedback/__init__.py"]
    hashes = {name: digest(source / name) for name in critical}
    for name, value in hashes.items():
        assert value == prior["source_sha256"][name], "Parent source changed: " + name
    plans, stats = [], {}
    current = initial
    for number, (stage, steps) in enumerate(STEPS.items(), 3):
        os.environ.update(TASK=stage, EXPERIMENT="lora-absadv-668542-" + stage)
        train, validation = manifest["train"][stage], manifest["validation"][stage]
        assert not set(train) & set(validation)
        assert validation[:len(manifest["validation"]["science"])] == manifest["validation"]["science"]
        for kind, files in [("train", train), ("test", validation)]:
            validate_group(stage + " " + kind, list(map(Path, files)))
            for filename in files:
                st = Path(filename).stat()
                stats[filename] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
        assert sum(pq.read_metadata(p).num_rows for p in train) >= 3000
        cmd = command(baseline, root, stage, current, manifest)
        with initialize_config_dir(version_base=None, config_dir=str(source / "verl/trainer/config")):
            cfg = compose(config_name="sdpo", overrides=cmd[5:])
        actor = cfg.actor_rollout_ref.actor
        sd = actor.self_distillation
        assert actor.policy_loss.loss_mode == "sdpo"
        assert sd.gradient_mode == "direct" and sd.group_reward_weighting == "abs_advantage"
        assert not sd.group_reward_gate and sd.teacher_path == str(current)
        assert cfg.actor_rollout_ref.model.path == str(current)
        assert cfg.actor_rollout_ref.model.lora_rank == 64 and cfg.actor_rollout_ref.model.lora_alpha == 128
        assert actor.optim.lr == 1e-5 and actor.optim.lr_warmup_steps == 0
        assert actor.ppo_micro_batch_size_per_gpu == 2
        assert cfg.data.seed == 42 and cfg.data.shuffle and cfg.data.train_batch_size == 32
        assert cfg.data.max_response_length == cfg.actor_rollout_ref.rollout.response_length == 2048
        assert cfg.trainer.total_training_steps == steps and cfg.trainer.warmup_checkpoint_steps == [steps]
        assert not cfg.trainer.val_before_train and cfg.trainer.test_freq == -1
        target = root / "hf_models" / f"{number:02d}-{stage}-raw"
        plans.append(dict(stage=stage, steps=steps, initial=str(current), target=str(target), command=cmd,
                          validation=validation, questions=sum(pq.read_metadata(p).num_rows for p in validation)))
        write(root / "audit" / (stage + "_command.json"), cmd)
        (root / "audit" / (stage + "_config.yaml")).write_text(OmegaConf.to_yaml(cfg, resolve=True))
        current = target
        print(f"PREFLIGHT {stage}: {steps} steps; fresh LoRA64; abs_advantage; gate=False; warmup=0", flush=True)
    evaluation_source = root / "evaluation_source"
    evaluation_hashes = {name: digest(evaluation_source / name) for name in ['verl/trainer/ppo/ray_trainer.py', 'verl/trainer/ppo/reward.py', 'verl/trainer/ppo/validation_pipeline.py', 'experiments/continual/warmup_ab_evaluate.py']}
    evidence = dict(evaluation_source=str(evaluation_source), evaluation_sha256=evaluation_hashes,
                    parent_job="668542", initial_model=str(initial), source=str(source),
                    source_sha256=hashes, input_stats=stats, driver_sha256=digest(Path(__file__)), plans=plans)
    marker = root / "preflight.json"
    if marker.exists():
        assert read(marker) == evidence, "Source/config/data changed after preflight"
    else:
        write(marker, evidence)
    print("PREFLIGHT PASSED: Tool50 -> Code20", flush=True)
    return evidence


def run(root, evidence):
    from experiments.continual.math_warmup_ab import validate_model
    source = Path(evidence["source"])
    assert os.environ.get("SLURM_JOB_ID"), "Submit through Slurm"
    with (root / "started.json").open("x") as stream:
        json.dump(dict(job_id=os.environ["SLURM_JOB_ID"], parent_job="668542"), stream)
    (root / "wandb").mkdir(exist_ok=True)
    os.environ.update(WANDB_MODE="offline", WANDB_DIR=str(root / "wandb"))
    for number, plan in enumerate(evidence["plans"], 3):
        stage, steps = plan["stage"], plan["steps"]
        os.environ.update(TASK=stage, EXPERIMENT="lora-absadv-668542-" + stage)
        print(f"START TRAIN {stage}: {steps} steps", flush=True)
        subprocess.run(plan["command"], cwd=source, check=True)
        checkpoint = root / "checkpoints" / stage / f"global_step_{steps}/actor"
        subprocess.run([sys.executable, "-m", "experiments.continual.lora_export", "--base", plan["initial"],
                        "--checkpoint", str(checkpoint), "--target", plan["target"]], cwd=source, check=True)
        validate_model(Path(plan["target"]))
        write(root / (stage + "_model_complete.json"), dict(model=plan["target"], steps=steps))
        name = f"{number:02d}-{stage}"
        evaluation_source = Path(evidence["evaluation_source"])
        for filename, checksum in evidence["evaluation_sha256"].items():
            assert digest(evaluation_source / filename) == checksum, "Evaluation runtime changed: " + filename
        evaluation_env = dict(os.environ, PYTHONPATH=str(evaluation_source), CODE_REWARD_MAX_CONCURRENCY="2")
        subprocess.run([sys.executable, str(evaluation_source / "experiments/continual/warmup_ab_evaluate.py"),
                        "--model", plan["target"], "--name", name, "--output-root", str(root / "evaluation"),
                        "--agent-loop-workers", "2", "--scorer",
                        str(source / "verl/utils/reward_score/feedback/__init__.py"),
                        "--val-files", *plan["validation"]], cwd=evaluation_source, env=evaluation_env, check=True)
        metrics = root / "evaluation" / name / "0.metrics.json"
        result = read(metrics)
        assert result["evaluation_kind"] == "test" and result["sampling_fraction"] == 1.0
        assert result["num_questions"] == plan["questions"] and result["num_samples"] == plan["questions"] * 8
        write(root / (stage + "_complete.json"), dict(model=plan["target"], steps=steps, metrics=str(metrics)))
        print("BOUNDARY COMPLETE " + stage, flush=True)
    write(root / "complete.json", dict(job_id=os.environ["SLURM_JOB_ID"], parent_job="668542", stage_steps=STEPS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.parent / "source"))
    evidence = preflight(args.parent, args.root, args.reference)
    if not args.preflight_only:
        run(args.root, evidence)
