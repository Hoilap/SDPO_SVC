"""Run four-stage full-parameter abs_advantage SDPO in an isolated snapshot."""

import argparse
import hashlib
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

from sdpo_full_50_50_50_20 import digest, read, validate_weights, write


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
OUTPUT = ROOT / "sdpo"
AUDIT = ROOT / "audit"
EXPERIMENT = "sdpo-absadv-lr1e6-m50-s50-t50-c20"
SAVES = {"math": [50], "science": [10, 50], "tool": [50], "code": [20]}
COLUMNS = ["AIME", "Math500", "GPQA", "SciKnowEval", "Tool", "LiveCodeBench"]
CODE_EVAL = ROOT / "code_eval_submission.json"


def model_path(number, stage, step=None):
    suffix = f"-step{step}" if step else ""
    return OUTPUT / "hf_models" / f"{number:02d}-{stage}{suffix}-raw"


def train_command(baseline, manifest, stage, model):
    overrides = dict(item.split("=", 1) for item in baseline[5:])
    steps = SAVES[stage]
    overrides.update({
        "data.train_files": json.dumps(manifest["train"][stage]),
        "data.val_files": json.dumps(manifest["validation"][stage]),
        "data.shuffle": str(stage != "math"),
        "actor_rollout_ref.model.path": str(model),
        "actor_rollout_ref.actor.fsdp_config.model_dtype": "fp32",
        "actor_rollout_ref.actor.self_distillation.teacher_path": str(model),
        "actor_rollout_ref.actor.self_distillation.gradient_mode": "direct",
        "actor_rollout_ref.actor.self_distillation.group_reward_gate": "False",
        "actor_rollout_ref.actor.self_distillation.group_reward_weighting": "abs_advantage",
        "actor_rollout_ref.actor.self_distillation.group_reward_epsilon": "1e-6",
        "trainer.total_training_steps": str(steps[-1]),
        "trainer.save_freq": str(steps[0]),
        "+trainer.warmup_checkpoint_steps": json.dumps(steps),
        "trainer.max_actor_ckpt_to_keep": str(len(steps)),
        "trainer.group_name": EXPERIMENT,
        "trainer.experiment_name": f"{EXPERIMENT}-{stage}",
        "trainer.default_local_dir": str(OUTPUT / "checkpoints" / stage),
        "custom_reward_function.path": str(SOURCE / "verl/utils/reward_score/feedback/__init__.py"),
    })
    return [sys.executable, *baseline[1:5], *(f"{key}={value}" for key, value in overrides.items())]


def evaluation_resources(stage, group):
    if stage == "code":
        resources = read(CODE_EVAL)["resources"]
        return resources["cpus"], resources["gpus"], resources["workers"] if group == "other" else 2
    return 16, 4, 2


def eval_command(stage, group, model, files, audit=False):
    output = (AUDIT if audit else OUTPUT) / "evaluation" / stage / group
    _, gpus, workers = evaluation_resources(stage, group)
    args = [
        sys.executable, str(SOURCE / "experiments/continual/warmup_ab_evaluate.py"),
        "--model", str(model), "--name", "full_test", "--output-root", str(output),
        "--slurm-resources", "--agent-loop-workers", str(gpus // 2),
        "--validation-reward-workers", str(workers),
        "--max-response-length", "2048",
        "--scorer", str(SOURCE / "verl/utils/reward_score/feedback/__init__.py"),
        "--val-files", *files,
    ]
    return args + ["--check-config-only"] if audit else args


def benchmark_name(path):
    path = Path(path)
    if path.stem in {"aime24", "aime25"}:
        return "AIME"
    if path.stem == "math500":
        return "Math500"
    if path.stem == "gpqa_diamond":
        return "GPQA"
    if "sciknoweval" in path.parts:
        return "SciKnowEval"
    if "tooluse" in path.parts:
        return "Tool"
    if path.stem == "livecodebench-v6":
        return "LiveCodeBench"
    raise ValueError(f"Unclassified benchmark {path}")


def audit_evaluation(stage, files, base, check_config):
    import pyarrow.parquet as pq

    # AIME and MATH-500 share the label 'math' in these files.
    groups = {"aime": list(files[:2]), "other": list(files[2:])}
    assert [Path(p).stem for p in groups["aime"]] == ["aime24", "aime25"]
    details = {}
    for group, paths in groups.items():
        counts = Counter()
        sources = {}
        for path in paths:
            column = benchmark_name(path)
            file_counts = Counter(pq.read_table(path, columns=["data_source"])["data_source"].to_pylist())
            assert file_counts, path
            for source, count in file_counts.items():
                assert sources.setdefault(source, column) == column, (source, path)
                counts[source] += count
        cpus, gpus, workers = evaluation_resources(stage, group)
        if check_config:
            env = dict(os.environ, SLURM_CPUS_PER_TASK=str(cpus), SLURM_GPUS_ON_NODE=str(gpus))
            subprocess.run(eval_command(stage, group, base, paths, audit=True), cwd=SOURCE, env=env, check=True)
        directory = AUDIT / "evaluation" / stage / group
        plan, = read(directory / "plan.json")
        assert plan["val_files"] == paths and plan["counts"] == counts
        invocation = read(directory / "full_test/invocation.json")
        assert {
            "++trainer.validation_pipeline=True", f"++trainer.validation_reward_num_workers={workers}",
            "reward_model.enable=False", "reward_model.use_reward_loop=False",
            f"ray_kwargs.ray_init.num_cpus={cpus}", f"trainer.n_gpus_per_node={gpus}",
        } <= set(invocation)
        details[group] = dict(files=paths, counts=dict(counts), benchmarks=sources,
                              longest_prompt=plan["longest_prompt"], max_prompt=plan["max_prompt_length"])
    return details


def preflight(check_config):
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    sys.path.insert(0, str(SOURCE))
    from data.preflight_rl_dataset import validate_group
    from verl.trainer.ppo.sdpo_group import compute_sdpo_group_weights

    for name, checksum in read(ROOT / "source_snapshot.json")["source_sha256"].items():
        assert digest(SOURCE / name) == checksum, name
    trainer = (SOURCE / "verl/trainer/ppo/ray_trainer.py").read_text()
    assert "pipeline = ValidationPipeline(" in trainer and "compute_sdpo_group_weights(" in trainer
    for rewards, expected in [([0, 0, 0, 0], [1.0] * 4), ([0, 0, 0, 1], [2 / 3] * 3 + [2.0])]:
        weights, _, _ = compute_sdpo_group_weights(
            torch.tensor(rewards).unsqueeze(1), ["test"] * 4, torch.ones(4, dtype=torch.bool),
            gate=False, weighting="abs_advantage", epsilon=1e-6,
        )
        torch.testing.assert_close(weights, torch.tensor(expected))
    manifest = read(ROOT / "reference_study.json")
    base = Path(manifest["base_model"])
    validate_weights(base)
    baseline = read(ROOT / "reference_train_command.json")
    assert baseline[1:5] == ["-m", "experiments.continual.warmup_ab_train", "--config-name", "sdpo"]
    stages = {}
    model = base
    previous_validation = []
    all_train = {path for files in manifest["train"].values() for path in files}
    for number, (stage, steps) in enumerate(SAVES.items(), 1):
        train, validation = manifest["train"][stage], manifest["validation"][stage]
        assert validation[:len(previous_validation)] == previous_validation and len(set(validation)) == len(validation)
        assert not all_train.intersection(validation)
        previous_validation = validation
        for file in train + validation:
            stat = Path(file).stat()
            assert dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) == manifest["input_file_stats"][file], file
        selection = manifest["selection"][stage]
        train_rows = [pq.read_metadata(file).num_rows for file in train]
        assert selection["files"] == train and selection["rows_by_file"] == train_rows
        if stage == "math":
            rows = next(pq.ParquetFile(train[0]).iter_batches(batch_size=3000)).to_pylist()
            actual = hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()
            assert actual == selection["first_3000_sha256"]
        else:
            rows = np.random.default_rng(42).choice(sum(train_rows), size=3000, replace=False)
            actual = hashlib.sha256(json.dumps(rows.tolist()).encode()).hexdigest()
            assert actual == selection["indices_sha256"]
        if check_config:
            assert validate_group(f"{stage} train", list(map(Path, train))) == sum(train_rows)
            assert validate_group(f"{stage} cumulative test", list(map(Path, validation))) > 0
        retained = selection["retained_after_prompt_filter"]
        assert retained // 32 >= steps[-1]
        os.environ.update(TASK=stage, EXPERIMENT=f"{EXPERIMENT}-{stage}")
        cmd = train_command(baseline, manifest, stage, model)
        with initialize_config_dir(version_base=None, config_dir=str(SOURCE / "verl/trainer/config")):
            cfg = compose(config_name="sdpo", overrides=cmd[5:])
        actor, rollout = cfg.actor_rollout_ref.actor, cfg.actor_rollout_ref.rollout
        sd = actor.self_distillation
        assert sd.gradient_mode == "direct" and sd.group_reward_weighting == "abs_advantage"
        assert not sd.group_reward_gate and sd.group_reward_epsilon == 1e-6 and sd.teacher_path == str(model)
        assert actor.policy_loss.loss_mode == "sdpo" and cfg.actor_rollout_ref.model.lora_rank == 0
        assert actor.fsdp_config.model_dtype == "fp32" and cfg.actor_rollout_ref.model.path == str(model)
        assert actor.optim.optimizer == "AdamW" and actor.optim.lr == 1e-6
        assert actor.optim.lr_scheduler_type == "constant" and actor.optim.lr_warmup_steps == 0
        assert cfg.trainer.total_training_steps == steps[-1] and cfg.trainer.total_epochs == 1
        assert cfg.trainer.save_freq == steps[0] and list(cfg.trainer.warmup_checkpoint_steps) == steps
        assert cfg.trainer.max_actor_ckpt_to_keep == len(steps) and cfg.trainer.resume_mode == "disable"
        assert list(actor.checkpoint.save_contents) == ["model", "extra"]
        assert not cfg.trainer.val_before_train and cfg.trainer.test_freq == -1
        assert actor.ppo_mini_batch_size == cfg.data.train_batch_size == 32 and actor.ppo_micro_batch_size_per_gpu == 1
        assert rollout.n == 4 and rollout.tensor_model_parallel_size == 2
        assert cfg.data.shuffle == (stage != "math") and cfg.data.seed == 42 and cfg.data.train_max_samples == 3000
        config = OmegaConf.to_yaml(cfg, resolve=True)
        path = AUDIT / f"{stage}_config.yaml"
        if check_config:
            write(AUDIT / f"{stage}_train_command.json", cmd)
            path.write_text(config)
        else:
            assert cmd == read(AUDIT / f"{stage}_train_command.json") and config == path.read_text()
        evaluation = audit_evaluation(stage, validation, base, check_config)
        stages[stage] = dict(steps=steps, model=str(model), train_rows=train_rows, retained=retained,
                             config_sha256=digest(path), evaluation=evaluation)
        model = model_path(number, stage)
        print(f"CONFIG VERIFIED {stage}: {steps[-1]} updates; save {steps}; FP32; abs_advantage", flush=True)
    plan = dict(stages=stages, base=str(base), launcher_sha256=digest(Path(__file__)),
                snapshot_sha256=digest(ROOT / "source_snapshot.json"))
    if check_config:
        write(ROOT / "preflight_passed.json", plan)
    else:
        assert plan == read(ROOT / "preflight_passed.json")
    print("PREFLIGHT PASSED: four-stage abs_advantage SDPO", flush=True)
    return plan


def export(number, stage, step, extra=False):
    from safetensors import safe_open

    checkpoint = OUTPUT / "checkpoints" / stage / f"global_step_{step}/actor"
    target = model_path(number, stage, step if extra else None)
    for rank in range(4):
        assert (checkpoint / f"model_world_size_4_rank_{rank}.pt").stat().st_size > 0
    subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                    "--local_dir", str(checkpoint), "--target_dir", str(target)], cwd=SOURCE, check=True)
    validate_weights(target)
    for shard in target.glob("*.safetensors"):
        with safe_open(shard, framework="pt") as handle:
            for key in handle.keys():
                assert handle.get_slice(key).get_dtype() == "F32", (shard, key)
    write(OUTPUT / f"{stage}_step{step}_export.json", dict(model=str(target), actor=str(checkpoint), dtype="F32"))
    return target


def score_stage(stage, model, evaluation):
    totals = Counter()
    questions = Counter()
    artifacts = {}
    for group, audit in evaluation.items():
        cpus, gpus, workers = evaluation_resources(stage, group)
        assert int(os.environ["SLURM_CPUS_PER_TASK"]) == cpus
        assert int(os.environ["SLURM_GPUS_ON_NODE"]) == gpus
        subprocess.run(eval_command(stage, group, model, audit["files"]), cwd=SOURCE, check=True)
        root = OUTPUT / "evaluation" / stage / group
        plan, = read(root / "plan.json")
        output = root / "full_test"
        metrics = output / "0.metrics.json"
        result = read(metrics)
        invocation = read(output / "invocation.json")
        assert plan["model"] == str(model) and plan["val_files"] == audit["files"]
        assert "actor_rollout_ref.model.path=" + str(model) in invocation
        assert f"++trainer.validation_reward_num_workers={workers}" in invocation
        assert plan["counts"] == result["questions_by_source"] == audit["counts"]
        assert result["evaluation_kind"] == "test" and result["sampling_fraction"] == 1.0
        counts = result["generations_by_source"]
        assert counts == {key: count * 8 for key, count in audit["counts"].items()}
        assert result["num_samples"] == plan["responses"] == sum(counts.values())
        assert result["pipeline_timing"]["enabled"]
        if stage == "code" and group == "other":
            print("CODE EVAL PIPELINE " + json.dumps(result["pipeline_timing"]), flush=True)
        for source, count in audit["counts"].items():
            scores = [v for key, v in result["metrics"].items() if key.endswith(f"/{source}/score/mean@8")]
            score, = scores
            column = audit["benchmarks"][source]
            totals[column] += score * count
            questions[column] += count
        artifacts[group] = str(metrics)
    scores = {column: 100 * totals[column] / questions[column] for column in COLUMNS if questions[column]}
    return dict(model=str(model), scores=scores, questions=dict(questions), metrics=artifacts)


def publish_results(results):
    write(OUTPUT / "results.json", results)
    rows = ["| 阶段 | " + " | ".join(COLUMNS) + " |", "| " + " | ".join(["---"] * 7) + " |"]
    for name, result in results.items():
        scores = result["scores"]
        cells = [f"{scores[key]:.2f}" if key in scores else "—" for key in COLUMNS]
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    (OUTPUT / "results.md").write_text("\n".join(rows) + "\n")


def run_code_evaluation():
    plan = read(ROOT / "preflight_passed.json")
    assert plan["launcher_sha256"] == digest(Path(__file__))
    assert plan["snapshot_sha256"] == digest(ROOT / "source_snapshot.json")
    for name, checksum in read(ROOT / "source_snapshot.json")["source_sha256"].items():
        assert digest(SOURCE / name) == checksum, name
    jobs = read(CODE_EVAL)
    handoff = read(OUTPUT / "code_evaluation_handoff.json")
    job = os.environ["SLURM_JOB_ID"]
    assert handoff["training_job"] == jobs["training_job"]
    assert handoff["evaluation_job"] == jobs["evaluation_job"] == job
    assert handoff["model"] == read(OUTPUT / "code_step20_export.json")["model"]
    model = Path(handoff["model"])
    validate_weights(model)
    results = read(OUTPUT / "results.json")
    assert list(results) == ["math", "science", "tool"]
    results["code"] = score_stage("code", model, plan["stages"]["code"]["evaluation"])
    publish_results(results)
    write(OUTPUT / "complete.json", dict(job_id=handoff["training_job"], evaluation_job=job,
                                        model=str(model), results=str(OUTPUT / "results.json")))
    print(f"BOUNDARY COMPLETE code: {results['code']['scores']}", flush=True)


def run(plan):
    job = os.environ["SLURM_JOB_ID"]
    assert os.environ["SLURM_CPUS_PER_TASK"] == "16" and os.environ["SLURM_GPUS_ON_NODE"] == "4"
    OUTPUT.mkdir(exist_ok=False)
    wandb = OUTPUT / "wandb"
    wandb.mkdir()
    os.environ.update(WANDB_MODE="offline", WANDB_DIR=str(wandb))
    write(OUTPUT / "started.json", dict(job_id=job, plan=plan))
    results = {}
    model = Path(plan["base"])
    for number, (stage, detail) in enumerate(plan["stages"].items(), 1):
        validate_weights(model)
        os.environ.update(TASK=stage, EXPERIMENT=f"{EXPERIMENT}-{stage}")
        cmd = read(AUDIT / f"{stage}_train_command.json")
        print(f"START TRAIN {stage}: {detail['steps'][-1]} updates; model={model}", flush=True)
        subprocess.run(cmd, cwd=SOURCE, check=True)
        for step in detail["steps"][:-1]:
            export(number, stage, step, extra=True)
        model = export(number, stage, detail["steps"][-1])
        if stage == "code":
            jobs = read(CODE_EVAL)
            assert jobs["training_job"] == job
            write(OUTPUT / "code_evaluation_handoff.json", dict(
                training_job=job, evaluation_job=jobs["evaluation_job"], model=str(model),
            ))
            print(f"CODE CHECKPOINT READY: {model}; evaluation job {jobs['evaluation_job']}", flush=True)
            return
        results[stage] = score_stage(stage, model, detail["evaluation"])
        publish_results(results)
        print(f"BOUNDARY COMPLETE {stage}: {results[stage]['scores']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--code-eval-only", action="store_true")
    args = parser.parse_args()
    if args.code_eval_only:
        run_code_evaluation()
    else:
        plan = preflight(check_config=args.preflight_only)
    if not (args.preflight_only or args.code_eval_only):
        run(plan)
