"""Restart Science from an existing Math boundary, then test only mathematics."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


def validate_hf_model(path):
    """Check that every indexed shard exists before reusing a completed model."""
    assert (path / "config.json").is_file(), path
    index = path / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        assert shards, index
        for name in shards:
            assert (path / name).is_file() and (path / name).stat().st_size > 0, path / name
    else:
        assert list(path.glob("*.safetensors")), path


def copy_bounded(source, destination):
    """Bound write sizes when publishing locally serialized shards to Lustre."""
    with open(source, "rb") as src, open(destination, "xb") as dst:
        shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
    shutil.copystat(source, destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["sdpo", "sdpo_svc"], required=True)
    parser.add_argument("--math-checkpoint", type=Path, help="Override the starting Math HF model")
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--experiment-name", help="Name for this controlled restart")
    parser.add_argument("--completed-training-root", type=Path,
                        help="Reuse a completed Science raw model; rerun SVC and evaluation only")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be nonnegative")
    project = Path.cwd()
    source = project / ("outputs/sdpo_cl_try/124450" if args.method == "sdpo"
                        else "outputs/sdpo_svc_cl_try/114597")
    model = source / "hf_models" / ("01-math-raw" if args.method == "sdpo" else "01-math-svc")
    if args.math_checkpoint is not None:
        model = args.math_checkpoint.resolve()
    base = (project / "../model/Qwen3-4B-Instruct-2507").resolve()
    for path in [model, base]:
        validate_hf_model(path)
    train_files = [str(project / "datasets/sciknoweval" / subject / "train.parquet")
                   for subject in ["biology", "chemistry", "material", "physics"]]
    math_files = [str(project / "outputs/sdpo_cl_try/124450/eval_data" / (name + ".parquet"))
                  for name in ["aime24", "aime25", "math500"]]
    validation = train_files.copy()
    validation = [p.replace("/train.parquet", "/test.parquet") for p in validation]
    validation += math_files + [str(project / "outputs/causal_tail_seed1/118343/data/normalized/gpqa_diamond.parquet")]
    from data.preflight_rl_dataset import validate_group
    import numpy as np
    import pyarrow.parquet as pq

    validate_group("shuffled Science train", [Path(p) for p in train_files])
    validate_group("Science + Math validation", [Path(p) for p in validation])
    counts = [pq.read_metadata(p).num_rows for p in train_files]
    indices = np.random.default_rng(42).choice(sum(counts), size=3000, replace=False)
    subjects = np.repeat(["biology", "chemistry", "material", "physics"], counts)
    sample_counts = dict(Counter(subjects[indices].tolist()))
    selection_hash = hashlib.sha256(json.dumps(indices.tolist()).encode()).hexdigest()
    print("SCIENCE SELECTION " + json.dumps(dict(seed=42, shuffle=True,
          counts=sample_counts, indices_sha256=selection_hash)), flush=True)
    job = os.environ.get("SLURM_JOB_ID", "preflight")
    root = project / "outputs/science_shuffle_restart" / args.method / job
    name = args.experiment_name or args.method + "-science-shuffle42"
    if Path(name).name != name or name in [".", ".."]:
        parser.error("--experiment-name must be a single directory name")
    print("RESTART CONFIG " + json.dumps(dict(method=args.method, source_model=str(model),
          warmup_steps=args.warmup_steps, experiment_name=name)), flush=True)
    checkpoint = root / "checkpoints" / name
    raw = root / "hf_models/02-science-raw"
    reused_training = None
    if args.completed_training_root is not None:
        if args.method != "sdpo_svc":
            parser.error("--completed-training-root is for SVC recovery")
        previous_root = args.completed_training_root.resolve()
        reused_training = json.loads((previous_root / "provenance.json").read_text())
        assert reused_training["method"] == args.method
        assert Path(reused_training["source_model"]).resolve() == model.resolve()
        assert reused_training["sampled_indices_sha256"] == selection_hash
        assert ("actor_rollout_ref.actor.optim.lr_warmup_steps=" + str(args.warmup_steps)
                in reused_training["train_command"])
        raw = previous_root / "hf_models/02-science-raw"
        validate_hf_model(raw)
        print("REUSE COMPLETED TRAINING " + str(raw), flush=True)
    final = raw if args.method == "sdpo" else root / "hf_models/02-science-svc"
    scorer = project / "verl/utils/reward_score/feedback/__init__.py"
    train = [sys.executable, "-m", "verl.trainer.main_ppo", "--config-name", "sdpo",
        "ray_kwargs.ray_init.num_cpus=24", "reward_model.launch_reward_fn_async=True",
        "reward_model.async_reward_num_workers=2",
        "data.train_files=" + json.dumps(train_files), "data.val_files=" + json.dumps(validation),
        "data.train_max_samples=3000", "data.train_batch_size=32", "data.shuffle=True", "data.seed=42",
        "data.training_val_fraction=0.1", "data.training_val_seed=42", "data.val_max_samples=-1",
        "data.val_batch_size=8", "data.filter_overlong_prompts_workers=4",
        "actor_rollout_ref.model.path=" + str(model),
        "actor_rollout_ref.actor.optim.lr=1e-5",
        "actor_rollout_ref.actor.optim.lr_warmup_steps=" + str(args.warmup_steps),
        "actor_rollout_ref.actor.ppo_mini_batch_size=32",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.rollout.n=4", "actor_rollout_ref.rollout.tensor_model_parallel_size=2",
        "actor_rollout_ref.rollout.agent.num_workers=2", "actor_rollout_ref.rollout.val_kwargs.n=8",
        "actor_rollout_ref.actor.self_distillation.teacher_path=" + str(model),
        "actor_rollout_ref.actor.self_distillation.teacher_init_alpha=1.0",
        "actor_rollout_ref.actor.self_distillation.teacher_update_rate=0.05",
        "actor_rollout_ref.actor.self_distillation.distillation_topk=100",
        "actor_rollout_ref.actor.self_distillation.alpha=0.5",
        "actor_rollout_ref.actor.self_distillation.dont_reprompt_on_self_success=True",
        "algorithm.rollout_correction.rollout_is=token", "trainer.project_name=SDPO",
        "trainer.group_name=science-shuffle-restart", "trainer.experiment_name=" + name,
        "trainer.logger=['console','wandb']", "trainer.default_local_dir=" + str(checkpoint),
        "trainer.resume_mode=disable", "trainer.total_epochs=1", "trainer.total_training_steps=null",
        "trainer.val_before_train=False", "trainer.val_reward_num_examine=0", "trainer.test_freq=33",
        "trainer.validation_data_dir=" + str(root / "evaluation/valid"),
        "trainer.validation_dump_generations=False", "trainer.save_freq=-1", "+trainer.final_hf_model_dir=" + str(raw),
        "trainer.max_actor_ckpt_to_keep=1", "trainer.n_gpus_per_node=4", "trainer.nnodes=1",
        "actor_rollout_ref.actor.checkpoint.save_contents=['hf_model']",
        "actor_rollout_ref.actor.checkpoint.load_contents=['model','extra']",
        "actor_rollout_ref.actor.checkpoint.async_save=False", "custom_reward_function.path=" + str(scorer)]
    calibrate = [sys.executable, "-m", "verl.model_merger.svc", "--base-model", str(base),
        "--previous-model", str(model), "--raw-model", str(raw), "--output-dir", str(final),
        "--rank", "64", "--oversample", "8", "--niter", "2", "--alpha", "1.0",
        "--strength", "0.5", "--devices", "cuda:0,cuda:1,cuda:2,cuda:3", "--seed", "0",
        "--cache-dir", str(root / "hf_cache")]
    evaluate = [sys.executable, "experiments/continual/evaluate_stage.py", "--model", str(final),
        "--name", name, "--output-root", str(root / "evaluation/test"),
        "--agent-loop-workers", "2", "--scorer", str(scorer), "--val-files", *math_files]
    print("TRAIN COMMAND " + shlex.join(train), flush=True)
    print("FINAL EVAL COMMAND " + shlex.join(evaluate), flush=True)
    if args.preflight_only:
        import yaml

        composed = subprocess.check_output([*train, "--cfg", "job"], text=True)
        config = yaml.safe_load(composed)
        actor = config["actor_rollout_ref"]
        assert actor["actor"]["optim"]["lr_warmup_steps"] == args.warmup_steps
        assert actor["model"]["path"] == str(model)
        assert actor["actor"]["self_distillation"]["teacher_path"] == str(model)
        assert config["data"]["shuffle"] is True and config["data"]["seed"] == 42
        print("PREFLIGHT COMPLETE: model, datasets and Hydra overrides verified", flush=True)
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Submit through Slurm; use --preflight-only on manager")
    root.mkdir(parents=True, exist_ok=False)
    os.environ.update(TASK="science", EXPERIMENT=name, WANDB_MODE="offline", WANDB_DIR=str(root / "wandb"))
    (root / "wandb").mkdir()
    scripts = [Path(__file__).resolve(), project / "experiments/continual/restart_science_shuffle.sbatch",
               project / "experiments/continual/evaluate_stage.py", scorer,
               project / "verl/utils/dataset/rl_dataset.py"]
    provenance = dict(method=args.method, source_model=str(model), base_model=str(base),
        job_id=job, seed=42, shuffle=True, warmup_steps=args.warmup_steps,
        experiment_name=name, subject_counts=sample_counts,
        completed_training_root=str(args.completed_training_root.resolve())
        if args.completed_training_root else None,
        sampled_indices_sha256=selection_hash, sampled_indices=indices.tolist(),
        repository_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={str(p.relative_to(project)): hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts},
        train_command=train, calibration_command=calibrate if args.method == "sdpo_svc" else None,
        evaluation_command=evaluate, wandb_mode="offline")
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for path in scripts[:2]:
        shutil.copy2(path, root / path.name)
    if reused_training is None:
        subprocess.run(train, check=True)
    if args.method == "sdpo_svc":
        # safetensors' direct Lustre write failed in job 126005. Serialize on
        # node-local tmpfs, then publish with bounded writes on the shared disk.
        with tempfile.TemporaryDirectory(prefix="science-svc-" + job + "-", dir="/dev/shm") as tmp:
            staged = Path(tmp) / "model"
            local_calibrate = list(calibrate)
            local_calibrate[local_calibrate.index("--output-dir") + 1] = str(staged)
            print("SVC LOCAL SERIALIZATION " + str(staged), flush=True)
            subprocess.run(local_calibrate, check=True)
            validate_hf_model(staged)
            final.parent.mkdir(parents=True, exist_ok=True)
            staging = final.with_name("." + final.name + ".copying")
            shutil.copytree(staged, staging, copy_function=copy_bounded)
            validate_hf_model(staging)
            staging.rename(final)
            print("SVC PUBLISHED " + str(final), flush=True)
    subprocess.run(evaluate, check=True)
    metrics_path = root / "evaluation/test" / name / "0.metrics.json"
    metrics = json.loads(metrics_path.read_text())
    assert metrics["num_questions"] == 560 and metrics["num_samples"] == 4480, metrics_path
    print("COMPLETE " + str(metrics_path), flush=True)


if __name__ == "__main__":
    main()
