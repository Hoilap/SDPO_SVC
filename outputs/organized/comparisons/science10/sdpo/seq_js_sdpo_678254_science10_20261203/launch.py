"""Train Science10 with the frozen Science50 setup from Slurm job 678254."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "seq_js_sdpo_m50_s50_lr1e6_20261126"
SOURCE = PARENT / "source"
PARENT_JOB = "678254"
STEP = 10
EXPERIMENT = "seq-js-sdpo-678254-science10"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def actor_shards(path):
    paths = [path / f"model_world_size_4_rank_{rank}.pt" for rank in range(4)]
    sizes = {p.name: p.stat().st_size for p in paths}
    if min(sizes.values()) <= 0:
        raise ValueError(f"Incomplete actor checkpoint: {path}")
    return sizes


def prepare():
    baseline_path = PARENT / "audit/science_train_command.json"
    baseline = read(baseline_path)
    if baseline != read(PARENT / "sdpo/science_train_command.json"):
        raise ValueError("The audited Science50 command differs from the command used in training")
    if baseline[1:5] != ["-m", "experiments.continual.warmup_ab_train", "--config-name", "sdpo"]:
        raise ValueError("Unexpected Science50 trainer command")
    parent = read(PARENT / "sdpo/complete.json")
    if parent["job_id"] != PARENT_JOB or parent["stage_steps"] != {"math": 50, "science": 50}:
        raise ValueError("Unexpected parent model lineage")
    args = dict(item.split("=", 1) for item in baseline[5:])
    model = Path(args["actor_rollout_ref.model.path"])
    if (model != PARENT / "sdpo/hf_models/01-math-raw"
            or str(model) != args["actor_rollout_ref.actor.self_distillation.teacher_path"]):
        raise ValueError("Science50 did not load the expected Math50 checkpoint")
    math_export = read(PARENT / "sdpo/math_export_complete.json")
    if math_export != {"model": str(model), "step": 50}:
        raise ValueError("The parent Math50 checkpoint export is incomplete")
    index = read(model / "model.safetensors.index.json")
    if not index["weight_map"] or any((model / name).stat().st_size <= 0 for name in set(index["weight_map"].values())):
        raise ValueError("The parent Math50 export is missing weights")

    science50 = PARENT / "sdpo/checkpoints/science/global_step_50/actor"
    actor_shards(science50)
    reference = read(PARENT / "reference_study.json")
    train_files = json.loads(args["data.train_files"])
    if train_files != reference["train"]["science"]:
        raise ValueError("Science train files differ from the reference manifest")
    for name in train_files:
        stat = Path(name).stat()
        if dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) != reference["input_file_stats"][name]:
            raise ValueError(f"Science training data changed: {name}")
    if args["actor_rollout_ref.actor.optim.lr"] != "1e-6" or args["trainer.resume_mode"] != "disable":
        raise ValueError("Unexpected Science50 optimizer configuration")

    args.update({
        "trainer.total_training_steps": str(STEP),
        "trainer.save_freq": str(STEP),
        "+trainer.warmup_checkpoint_steps": json.dumps([STEP]),
        "trainer.default_local_dir": str(ROOT / "checkpoints/science"),
        "trainer.group_name": EXPERIMENT,
        "trainer.experiment_name": EXPERIMENT,
        "trainer.val_before_train": "False",
        "trainer.test_freq": "-1",
        "trainer.val_only": "False",
    })
    command = [sys.executable, *baseline[1:5], *(key + "=" + value for key, value in args.items())]
    provenance = dict(parent_job=int(PARENT_JOB), source=str(SOURCE),
                      source_snapshot_sha256=hashlib.sha256((PARENT / "source_snapshot.json").read_bytes()).hexdigest(),
                      parent_command_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                      math50=str(model), science50_actor=str(science50), science_steps=STEP,
                      learning_rate=1e-6, evaluation=False, train_files=train_files)
    return command, provenance


def resolved_config(command, provenance):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    os.environ.update(TASK="science", EXPERIMENT=EXPERIMENT)
    with initialize_config_dir(version_base=None, config_dir=str(SOURCE / "verl/trainer/config")):
        cfg = compose(config_name="sdpo", overrides=command[5:])
    config = OmegaConf.to_container(cfg, resolve=True)
    trainer = config["trainer"]
    actor = config["actor_rollout_ref"]["actor"]
    if (trainer["total_training_steps"], trainer["save_freq"], list(trainer["warmup_checkpoint_steps"])) != (10, 10, [10]):
        raise ValueError("Expected one checkpoint at step 10")
    if trainer["val_before_train"] or trainer["val_only"] or trainer["test_freq"] != -1:
        raise ValueError("Validation must be disabled")
    if (config["actor_rollout_ref"]["model"]["path"] != provenance["math50"]
            or actor["self_distillation"]["teacher_path"] != provenance["math50"]
            or actor["self_distillation"]["gradient_mode"] != "sequence_pg"
            or actor["self_distillation"]["sequence_reward_reduction"] != "mean"
            or actor["optim"]["lr"] != 1e-6
            or actor["optim"]["lr_scheduler_type"] != "constant"
            or actor["checkpoint"]["save_contents"] != ["model", "extra"]):
        raise ValueError("Resolved config differs from the parent Science50 setup")
    return OmegaConf.to_yaml(cfg, resolve=True)


def run():
    command, provenance = prepare()
    config = resolved_config(command, provenance)
    env = dict(os.environ, PYTHONPATH=str(SOURCE), WANDB_MODE="offline", WANDB_DIR=str(ROOT))
    job = int(os.environ["SLURM_JOB_ID"])
    (ROOT / "config.yaml").write_text(config)
    write(ROOT / "train_command.json", command)
    with (ROOT / "started.json").open("x") as stream:
        json.dump(dict(job_id=job, **provenance), stream, indent=2)
    print(f"PREFLIGHT PASSED, parent {PARENT_JOB}, Science{STEP}, evaluation disabled.", flush=True)
    subprocess.run(command, cwd=SOURCE, env=env, check=True)
    checkpoint = ROOT / f"checkpoints/science/global_step_{STEP}/actor"
    write(ROOT / "training_complete.json",
          dict(job_id=job, actor=str(checkpoint), shard_sizes=actor_shards(checkpoint), **provenance))
    print(f"TRAINING COMPLETE {checkpoint}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--preflight"]:
        command, details = prepare()
        resolved_config(command, details)
        print(json.dumps(details, indent=2))
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit("Usage: launch.py [--preflight]")
