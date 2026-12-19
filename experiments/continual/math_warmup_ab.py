"""Paired Math warmup pilot: identical base -> Math(w0/w10) -> Science(w10)."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_model(model):
    assert (model / "config.json").is_file(), model
    index = model / "model.safetensors.index.json"
    names = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else [
        p.name for p in model.glob("*.safetensors")]
    assert names, model
    for name in names:
        assert (model / name).stat().st_size > 0, model / name


def training_command(project, root, stage, model, files, validation, seed, warmup):
    steps = [93] if stage == "math" else [10, 33, 66, 93]
    return [sys.executable, "-m", "experiments.continual.warmup_ab_train", "--config-name", "sdpo",
        "ray_kwargs.ray_init.num_cpus=24", "reward_model.launch_reward_fn_async=True",
        "reward_model.async_reward_num_workers=2", "data.train_files=" + json.dumps(files),
        "data.val_files=" + json.dumps(validation), "data.train_max_samples=3000",
        "data.train_batch_size=32", "data.shuffle=" + str(stage == "science"), f"data.seed={seed}",
        "data.max_prompt_length=2048", "data.max_response_length=2048", "max_model_len=18944",
        "data.training_val_fraction=0.1", "data.training_val_seed=42", "data.val_max_samples=-1",
        "data.val_batch_size=8", "data.filter_overlong_prompts_workers=4",
        "actor_rollout_ref.model.path=" + str(model),
        f"actor_rollout_ref.actor.data_loader_seed={seed}",
        f"actor_rollout_ref.actor.fsdp_config.seed={seed}", f"actor_rollout_ref.ref.fsdp_config.seed={seed}",
        "actor_rollout_ref.actor.optim.lr=1e-5", f"actor_rollout_ref.actor.optim.lr_warmup_steps={warmup}",
        "actor_rollout_ref.actor.ppo_mini_batch_size=32", "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.rollout.n=4", "actor_rollout_ref.rollout.tensor_model_parallel_size=2",
        "actor_rollout_ref.rollout.agent.num_workers=2", "actor_rollout_ref.rollout.val_kwargs.n=8",
        "actor_rollout_ref.actor.self_distillation.teacher_path=" + str(model),
        "actor_rollout_ref.actor.self_distillation.teacher_init_alpha=1.0",
        "actor_rollout_ref.actor.self_distillation.teacher_update_rate=0.05",
        "actor_rollout_ref.actor.self_distillation.distillation_topk=100",
        "actor_rollout_ref.actor.self_distillation.alpha=0.5",
        "actor_rollout_ref.actor.self_distillation.dont_reprompt_on_self_success=True",
        "algorithm.rollout_correction.rollout_is=token", "trainer.project_name=SDPO",
        "trainer.group_name=math-warmup-ab", f"trainer.experiment_name={root.parent.name}-{stage}",
        "trainer.logger=['console','wandb']", "trainer.default_local_dir=" + str(root / "checkpoints" / stage),
        "trainer.resume_mode=disable", "trainer.total_epochs=1", "trainer.total_training_steps=93",
        "trainer.val_before_train=False", "trainer.test_freq=-1", "trainer.val_reward_num_examine=0",
        "trainer.validation_dump_generations=False", "trainer.save_freq=1",
        f"+trainer.warmup_checkpoint_steps={json.dumps(steps)}",
        f"trainer.max_actor_ckpt_to_keep={len(steps)}", "trainer.n_gpus_per_node=4", "trainer.nnodes=1",
        "actor_rollout_ref.actor.checkpoint.save_contents=['model','extra']",
        "actor_rollout_ref.actor.checkpoint.load_contents=['model','extra']",
        "actor_rollout_ref.actor.checkpoint.async_save=False",
        "custom_reward_function.path=" + str(project / "verl/utils/reward_score/feedback/__init__.py")]


def summarize_answers(directory):
    raw = directory / "0.jsonl"
    questions = defaultdict(lambda: dict(samples=0, correct=0, truncated=0, characters=0,
                                        repeat8_sum=0.0))
    archive = directory / "0.jsonl.gz"
    with raw.open() as src, gzip.open(archive, "wt", compresslevel=1) as dst:
        for line in src:
            dst.write(line)
            d = json.loads(line)
            key = hashlib.sha256((d["data_source"] + "\0" + d["input"]).encode()).hexdigest()
            row = questions[key]
            row["source"] = d["data_source"]
            row["samples"] += 1
            row["correct"] += int(d.get("acc", d["score"]) > 0)
            row["truncated"] += int(d.get("truncated", 0))
            row["characters"] += len(d["output"])
            words = d["output"].split()
            grams = [tuple(words[i:i + 8]) for i in range(max(0, len(words) - 7))]
            row["repeat8_sum"] += 1 - len(set(grams)) / len(grams) if grams else 0
    metrics = json.loads((directory / "0.metrics.json").read_text())
    assert sum(r["samples"] for r in questions.values()) == metrics["num_samples"]
    # Identical benchmark prompts can occur more than once. Pool their samples
    # explicitly rather than failing after a successful evaluation.
    assert all(r["samples"] > 0 and r["samples"] % 8 == 0 for r in questions.values())
    # Validate the archive before removing this job's transient uncompressed dump.
    h = hashlib.sha256()
    with gzip.open(archive, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    assert h.hexdigest() == digest(raw), archive
    (directory / "questions.json").write_text(json.dumps(dict(questions), indent=2) + "\n")
    raw.unlink()
    return dict(questions)


def evaluate(project, root, model, name, files, math_files):
    command = [sys.executable, "experiments/continual/warmup_ab_evaluate.py", "--model", str(model),
        "--name", name, "--output-root", str(root / "evaluation"), "--agent-loop-workers", "2",
        "--dump-generations", "--scorer", str(project / "verl/utils/reward_score/feedback/__init__.py"),
        "--val-files", *files]
    subprocess.run(command, check=True)
    directory = root / "evaluation" / name
    questions = summarize_answers(directory)
    subprocess.run([sys.executable, "experiments/continual/warmup_reference_nll.py", "--model", str(model),
                    "--output", str(directory / "reference_nll.json"), "--val-files", *math_files], check=True)
    return questions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--math-warmup", type=int, choices=[0, 10], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    project = Path.cwd()
    base = (project / "../model/Qwen3-4B-Instruct-2507").resolve()
    validate_model(base)
    job = os.environ.get("SLURM_JOB_ID", "preflight")
    root = project / "outputs/math_warmup_ab" / f"math-w{args.math_warmup}-seed{args.seed}" / job
    math_model = root / "hf_models/01-math"
    math_train = [str(project / "datasets/cl/math/DAPO-Math-17k/data/dapo-math-17k.parquet")]
    science_train = [str(project / "datasets/sciknoweval" / s / "train.parquet")
                     for s in ["biology", "chemistry", "material", "physics"]]
    math_files = [str(project / "outputs/sdpo_cl_try/124450/eval_data" / (n + ".parquet"))
                  for n in ["aime24", "aime25", "math500"]]
    science_eval = [f.replace("/train.parquet", "/test.parquet") for f in science_train]
    validation = math_files + science_eval + [str(project / "outputs/causal_tail_seed1/118343/data/normalized/gpqa_diamond.parquet")]
    from data.preflight_rl_dataset import validate_group
    import numpy as np
    import pyarrow.parquet as pq
    from hydra import compose, initialize_config_dir

    validate_group("Math training", [Path(p) for p in math_train])
    validate_group("Science training", [Path(p) for p in science_train])
    validate_group("held-out evaluation", [Path(p) for p in validation])
    math_rows = next(pq.ParquetFile(math_train[0]).iter_batches(batch_size=3000)).to_pylist()
    assert len(math_rows) == 3000
    math_hash = hashlib.sha256(json.dumps(math_rows, sort_keys=True, default=str).encode()).hexdigest()
    counts = [pq.read_metadata(p).num_rows for p in science_train]
    indices = np.random.default_rng(args.seed).choice(sum(counts), size=3000, replace=False)
    subjects = np.repeat(["biology", "chemistry", "material", "physics"], counts)
    selection = dict(math_first_3000_sha256=math_hash, science_indices=indices.tolist(),
                     science_indices_sha256=hashlib.sha256(json.dumps(indices.tolist()).encode()).hexdigest(),
                     science_counts=dict(Counter(subjects[indices].tolist())))
    commands = {
        "math": training_command(project, root, "math", base, math_train, math_files, args.seed, args.math_warmup),
        "science": training_command(project, root, "science", math_model, science_train, validation, args.seed, 10)}
    for stage, command in commands.items():
        # Compose in-process: checking overrides must not repeatedly import
        # PyTorch/Ray in extra processes on the manager's slow shared filesystem.
        with initialize_config_dir(version_base=None, config_dir=str(project / "verl/trainer/config")):
            composed = compose(config_name="sdpo", overrides=command[5:])
        a = composed["actor_rollout_ref"]
        assert a["actor"]["optim"]["lr_warmup_steps"] == (args.math_warmup if stage == "math" else 10)
        assert a["model"]["path"] == a["actor"]["self_distillation"]["teacher_path"]
        assert composed["trainer"]["test_freq"] == -1
        assert composed["data"]["max_response_length"] == 2048
        assert composed["trainer"]["warmup_checkpoint_steps"] == ([93] if stage == "math" else [10, 33, 66, 93])
        assert composed["data"]["seed"] == args.seed
        print("CONFIG VERIFIED " + stage + " " + json.dumps(dict(warmup=a["actor"]["optim"]["lr_warmup_steps"],
              model=a["model"]["path"], shuffle=composed["data"]["shuffle"],
              max_response_length=composed["data"]["max_response_length"])), flush=True)
    print("DATA SELECTION " + json.dumps({k:v for k,v in selection.items() if k != "science_indices"}), flush=True)
    if args.preflight_only:
        print("PREFLIGHT COMPLETE", flush=True)
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Submit through Slurm")
    root.mkdir(parents=True, exist_ok=False)
    (root / "wandb").mkdir()
    os.environ.update(WANDB_MODE="offline", WANDB_DIR=str(root / "wandb"))
    sources = [Path(__file__).resolve(), project / "experiments/continual/math_warmup_ab.sbatch",
        project / "experiments/continual/warmup_ab_train.py", project / "experiments/continual/warmup_reference_nll.py",
        project / "experiments/continual/warmup_ab_evaluate.py", project / "verl/trainer/ppo/ray_trainer.py",
        project / "verl/workers/actor/dp_actor.py", project / "verl/utils/torch_functional.py",
        project / "verl/utils/dataset/rl_dataset.py", project / "verl/utils/reward_score/feedback/__init__.py",
        project / "verl/utils/reward_score/feedback/math.py", project / "verl/trainer/config/sdpo.yaml",
        project / "verl/trainer/config/user.yaml"]
    provenance = dict(job_id=job, base_model=str(base), math_warmup=args.math_warmup, science_warmup=10,
        seed=args.seed, rollout_seed=0, selection=selection, commands=commands,
        source_sha256={str(p.relative_to(project)):digest(p) for p in sources},
        base_files_sha256={p.name:digest(p) for p in base.glob("*.json")},
        base_weight_files={p.name:p.stat().st_size for p in base.glob("*.safetensors")},
        repository_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for p in sources[:5]:
        shutil.copy2(p, root / p.name)
    os.environ.update(TASK="math", EXPERIMENT=f"math-w{args.math_warmup}-math")
    subprocess.run(commands["math"], check=True)

    def merge(stage, step, output):
        actor = root / "checkpoints" / stage / f"global_step_{step}" / "actor"
        assert actor.is_dir(), actor
        subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                        "--local_dir", str(actor), "--target_dir", str(output)], check=True)
        validate_model(output)

    merge("math", 93, math_model)
    os.environ.update(TASK="science", EXPERIMENT=f"math-w{args.math_warmup}-science")
    subprocess.run(commands["science"], check=True)
    baseline = evaluate(project, root, math_model, "after_math", math_files, math_files)
    retention = {}
    for step in [10, 33, 66, 93]:
        with tempfile.TemporaryDirectory(prefix=f"warmup-ab-{job}-{step}-", dir="/dev/shm") as tmp:
            target = root / "hf_models/02-science" if step == 93 else Path(tmp) / "hf_model"
            merge("science", step, target)
            questions = evaluate(project, root, target, f"science_step_{step}",
                                 validation if step == 93 else math_files, math_files)
            assert baseline.keys() <= questions.keys()
            by_source = {}
            for source in ["math", "math500"]:
                keys = [k for k,v in baseline.items() if v["source"] == source]
                solved = [k for k in keys if baseline[k]["correct"] > 0]
                before = sum(baseline[k]["correct"] for k in keys) / sum(baseline[k]["samples"] for k in keys)
                after = sum(questions[k]["correct"] for k in keys) / sum(questions[k]["samples"] for k in keys)
                by_source[source] = dict(before_mean8=before, after_mean8=after, forgetting=before-after,
                    previously_solved=len(solved), retained_solved=sum(questions[k]["correct"] > 0 for k in solved))
            retention[step] = by_source
            (root / "retention.json").write_text(json.dumps(retention, indent=2) + "\n")
    print("COMPLETE MATH WARMUP A/B ARM " + str(root), flush=True)


if __name__ == "__main__":
    main()
