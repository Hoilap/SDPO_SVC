"""Run the four Math50-to-Science50 crossover arms from frozen configs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
GRPO = OUT / "grpo_math50_ref589465_592879/study-20261115-lr1e6-relaunch668488"
SST = OUT / "sdpo_sst_refresh10/study-20261119-m50-s50"
PLAIN = OUT / "sdpo_full/study-20261117-lr1e6-m50-s50-t50-c20"
SOURCE = SST / "source"
SCORER = SOURCE / "verl/utils/reward_score/feedback/__init__.py"
ARMS = {
    "grpo-sdpo": ("grpo", "sdpo"),
    "grpo-sst": ("grpo", "sst"),
    "sst-grpo": ("sst", "grpo"),
    "sst-sdpo": ("sst", "sdpo"),
}
COUNTS = {"aime24": 30, "aime25": 30, "math500": 500, "sciknoweval": 434, "gpqa": 198}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_command(command, experiment, **kwargs):
    env = dict(os.environ, PYTHONPATH=str(SOURCE), PYTHONDONTWRITEBYTECODE="1",
               TASK="science", EXPERIMENT=experiment)
    return subprocess.run(command, cwd=SOURCE, env=env, check=True, **kwargs)


def validate_model(model):
    from safetensors import safe_open

    assert (model / "config.json").is_file(), model
    index = read(model / "model.safetensors.index.json")["weight_map"]
    actual = {}
    for filename in set(index.values()):
        with safe_open(model / filename, framework="pt") as shard:
            actual.update({name: filename for name in shard.keys()})
    assert actual == index, model


def original_command(dest, model, method):
    baseline = read(PLAIN / "audit/science_train_command.json")
    assert baseline[1:5] == [
        "-m", "experiments.continual.warmup_ab_train", "--config-name", "sdpo",
    ]
    overrides = dict(item.split("=", 1) for item in baseline[5:])
    overrides.update({
        "actor_rollout_ref.model.path": str(model),
        "actor_rollout_ref.actor.self_distillation.teacher_path": str(model),
        "actor_rollout_ref.actor.policy_loss.loss_mode": "vanilla" if method == "grpo" else "sdpo",
        "actor_rollout_ref.actor.optim.lr": "1e-6",
        "actor_rollout_ref.actor.checkpoint.save_contents": "['model','extra']",
        "custom_reward_function.path": str(SCORER),
        "trainer.default_local_dir": str(dest / "checkpoints/science"),
        "trainer.group_name": "math-science-cross-20261129",
        "trainer.experiment_name": dest.name + "-science50",
    })
    if method == "sst":
        overrides.update({
            "actor_rollout_ref.actor.optim.optimizer": "SSTAdamW",
            "actor_rollout_ref.actor.optim.optimizer_impl": "verl.utils.sst_adamw",
            "actor_rollout_ref.actor.optim.override_optimizer_config": "{sst_protection:0.99,sst_refresh_interval:10}",
        })
    return [sys.executable, *baseline[1:5], *(f"{key}={value}" for key, value in overrides.items())]


def prepare_inputs():
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    manifests = [read(study / "reference_study.json") for study in (GRPO, SST, PLAIN)]
    manifest = manifests[0]
    train = manifest["train"]["science"]
    tests = manifest["validation"]["science"]
    selection = manifest["selection"]["science"]
    for other in manifests[1:]:
        assert other["base_model"] == manifest["base_model"]
        assert other["train"]["science"] == train and other["validation"]["science"] == tests
        assert other["selection"]["science"]["indices_sha256"] == selection["indices_sha256"]
    for name in train + tests:
        stat = Path(name).stat()
        assert dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) == manifest["input_file_stats"][name], name
    train_rows = sum(pq.read_metadata(file).num_rows for file in train)
    indices = np.random.default_rng(42).choice(train_rows, size=3000, replace=False)
    assert hashlib.sha256(json.dumps(indices.tolist()).encode()).hexdigest() == selection["indices_sha256"]
    assert selection["retained_after_prompt_filter"] == 3000
    eval_files = []
    counts = dict.fromkeys(COUNTS, 0)
    for file in tests:
        path = Path(file)
        if path.stem in ("aime24", "aime25"):
            table = pq.read_table(file)
            source = table.column("data_source")
            assert set(source.to_pylist()) == {"math"}
            labelled = ROOT / "evaluation_inputs" / path.name
            labelled.parent.mkdir(exist_ok=True)
            column = table.schema.get_field_index("data_source")
            aliased = table.set_column(column, table.schema.field(column),
                                       pa.array([path.stem] * len(table), type=source.type))
            if not labelled.exists():
                pq.write_table(aliased, labelled)
            assert pq.read_table(labelled).equals(aliased)
            file = str(labelled)
        for source in pq.read_table(file, columns=["data_source"]).column(0).to_pylist():
            counts[source] += 1
        eval_files.append(file)
    assert counts == COUNTS, counts
    return dict(train=train, tests=tests, eval_files=eval_files, train_rows=train_rows,
                base=manifest["base_model"], indices_sha256=selection["indices_sha256"],
                selected_prompt_sha256=selection["selected_prompt_sha256"],
                retained=selection["retained_after_prompt_filter"])


def evaluator(dest, model, shared, name):
    return [sys.executable, str(SST / "evaluate.py"), "--model", str(model),
            "--name", name, "--output-root", str(dest / name), "--agent-loop-workers", "2",
            "--scorer", str(ROOT / "eval_score.py"), "--val-files", *shared["eval_files"]]


def preflight():
    import yaml

    shared = prepare_inputs()
    snapshot = read(SST / "source_snapshot.json")["source_sha256"]
    for name, digest in snapshot.items():
        assert sha(SOURCE / name) == digest, name
    write(ROOT / "inputs.json", shared)
    common = ["eval_score.py", "launch.py", "spectra.py", "measure_equal_step_geometry.py"]
    code_hashes = {str(ROOT / name): sha(ROOT / name) for name in common}
    code_hashes[str(SST / "evaluate.py")] = sha(SST / "evaluate.py")
    specs = {
        "grpo": (GRPO, "grpo/complete.json", "grpo/hf_models/01-math-raw", GRPO / "audit/config.yaml",
                 OUT / "r_free_compare_20261128/668499/fp32_projections", 668499, 1e-6),
        "sst": (SST, "sdpo/math_complete.json", "sdpo/hf_models/01-math-raw", SST / "audit/math_config.yaml",
                OUT / "r_free_20261127/fp32_projections", 674031, 1e-5),
    }
    for arm, (start, method) in ARMS.items():
        dest = ROOT / arm
        dest.mkdir(exist_ok=True)
        parent, marker, relative, math_cfg, fp32, math_job, math_lr = specs[start]
        completion = read(parent / marker)
        model = parent / relative
        assert Path(completion["model"]) == model and completion.get("step", completion.get("steps")) == 50
        config = yaml.safe_load(math_cfg.read_text())
        assert config["actor_rollout_ref"]["actor"]["optim"]["lr"] == math_lr
        validate_model(model)
        assert len(read(fp32 / "model.safetensors.index.json")["weight_map"]) == 252
        command = original_command(dest, model, method)
        composed = run_command([*command, "--cfg", "job", "--resolve"], arm, capture_output=True, text=True)
        (dest / "science_config.yaml").write_text(composed.stdout)
        config = yaml.safe_load(composed.stdout)
        actor = config["actor_rollout_ref"]["actor"]
        rollout = config["actor_rollout_ref"]["rollout"]
        data = config["data"]
        trainer = config["trainer"]
        optim = actor["optim"]
        assert config["actor_rollout_ref"]["model"]["path"] == str(model)
        assert actor["self_distillation"]["teacher_path"] == str(model)
        assert config["actor_rollout_ref"]["model"]["lora_rank"] == 0 and actor["strategy"] == "fsdp"
        assert actor["fsdp_config"]["model_dtype"] == "fp32"
        assert actor["policy_loss"]["loss_mode"] == ("vanilla" if method == "grpo" else "sdpo")
        assert config["algorithm"]["adv_estimator"] == "grpo"
        assert not actor["use_kl_loss"] and not config["algorithm"]["use_kl_in_reward"]
        assert not config["algorithm"]["norm_adv_by_std_in_grpo"]
        assert optim["optimizer"] == ("SSTAdamW" if method == "sst" else "AdamW")
        assert optim["lr"] == 1e-6 and optim["lr_warmup_steps"] == 0 and optim["lr_scheduler_type"] == "constant"
        assert optim["weight_decay"] == .01 and optim["betas"] == [.9, .999] and optim["clip_grad"] == 1
        assert data["train_files"] == shared["train"] and data["val_files"] == shared["tests"]
        assert data["seed"] == actor["data_loader_seed"] == 42 and data["shuffle"]
        assert data["train_max_samples"] == 3000 and data["filter_overlong_prompts"]
        assert data["max_prompt_length"] == data["max_response_length"] == 2048
        assert data["train_batch_size"] == actor["ppo_mini_batch_size"] == 32
        assert actor["ppo_micro_batch_size_per_gpu"] == actor["ppo_epochs"] == 1
        assert rollout["n"] == 4 and rollout["tensor_model_parallel_size"] == 2
        assert rollout["temperature"] == rollout["top_p"] == 1
        assert trainer["total_training_steps"] == trainer["save_freq"] == 50 and trainer["total_epochs"] == 1
        assert trainer["warmup_checkpoint_steps"] == [50] and trainer["resume_mode"] == "disable"
        assert trainer["n_gpus_per_node"] == 4 and not trainer["val_before_train"] and trainer["test_freq"] == -1
        if method == "sst":
            assert optim["override_optimizer_config"] == {"sst_protection": .99, "sst_refresh_interval": 10}
        baseline_eval = evaluator(dest, model, shared, "math50")
        final = dest / "hf_models/02-science-raw"
        evaluation = evaluator(dest, final, shared, "science50")
        probe = baseline_eval.copy()
        probe[probe.index("--output-root") + 1] = str(dest / "eval_preflight")
        run_command([*probe, "--preflight-only"], arm)
        write(dest / "preflight.json", dict(
            arm=arm, start=start, method=method, math_job=math_job, math_lr=math_lr,
            initial=str(model), math_fp32=str(fp32), base=shared["base"], final=str(final),
            train=command, evaluation=evaluation, baseline_eval=baseline_eval if method == "sdpo" else None,
            source=str(SOURCE), snapshot_sha256=sha(SST / "source_snapshot.json"), code_hashes=code_hashes,
            actor=str(dest / "checkpoints/science/global_step_50/actor"),
        ))
        print("PREFLIGHT PASSED", arm, "Science LR", optim["lr"], "Science training rows", shared["retained"],
              "test questions", sum(COUNTS.values()), flush=True)


def evaluate(command, dest, name):
    path = dest / name / name / "0.metrics.json"
    if not path.exists():
        run_command(command, dest.name)
    metrics = read(path)
    assert metrics["questions_by_source"] == COUNTS
    assert metrics["num_questions"] == sum(COUNTS.values()) and metrics["num_samples"] == sum(COUNTS.values()) * 8
    assert metrics["evaluation_kind"] == "test" and metrics["sampling_fraction"] == 1
    for source in COUNTS:
        matches = [value for key, value in metrics["metrics"].items() if f"/{source}/score/mean@8" in key]
        assert len(matches) == 1, (source, path)
    return str(path)


def run(arm, phase):
    dest = ROOT / arm
    plan = read(dest / "preflight.json")
    for filename, digest in plan["code_hashes"].items():
        assert sha(Path(filename)) == digest, filename
    assert sha(SST / "source_snapshot.json") == plan["snapshot_sha256"]
    job = os.environ["SLURM_JOB_ID"]
    actor = Path(plan["actor"])
    model = Path(plan["final"])
    if phase == "all":
        with (dest / "started.json").open("x") as stream:
            json.dump({"job_id": job, "arm": arm}, stream)
        print("START TRAIN", arm, os.environ.get("SLURMD_NODENAME"), flush=True)
        run_command(plan["train"], arm)
    if phase in ("all", "evaluate"):
        assert len(list(actor.glob("model_world_size_4_rank_*.pt"))) == 4
        if not model.exists():
            run_command([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                         "--local_dir", str(actor), "--target_dir", str(model)], arm)
        validate_model(model)
        write(dest / "trained.json", {"model": str(model), "actor": str(actor), "steps": 50})
        final = evaluate(plan["evaluation"], dest, "science50")
        baseline = evaluate(plan["baseline_eval"], dest, "math50") if plan["baseline_eval"] else None
        write(dest / "evaluated.json", dict(science50=final, math50=baseline))
        print("FULL EVALUATION VERIFIED", arm, flush=True)
    assert (dest / "evaluated.json").is_file()
    run_command([sys.executable, str(ROOT / "spectra.py"), str(dest)], arm)
    assert (dest / "spectra_summary.json").is_file()
    write(dest / "complete.json", dict(job_id=job, arm=arm, model=plan["final"]))
    print("CROSSOVER COMPLETE", arm, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--phase", choices=("all", "evaluate", "spectra"), default="all")
    args = parser.parse_args()
    if args.prepare:
        preflight()
    elif args.arm:
        run(args.arm, args.phase)
    else:
        parser.error("--arm required for a job")
