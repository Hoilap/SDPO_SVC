"""Re-evaluate the completed 705318 stage checkpoints with 8192-token answers."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import subprocess
import sys
import tempfile


RUN = Path(__file__).resolve().parent
STUDY = RUN.parent
SOURCE = STUDY / "source"
STAGES = {"math": (1, 50), "science": (2, 50), "tool": (3, 50), "code": (4, 20)}
BENCHMARKS = ("AIME", "Math500", "GPQA", "SciKnowEval", "Tool", "LiveCodeBench")
MAX_RESPONSE = 8192
CPUS = 24
GPUS = 4


def read(path):
    return json.loads(path.read_text())


def write(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def write_json(path, data):
    write(path, json.dumps(data, indent=2) + "\n")


def assert_sampling(args):
    assert {
        "actor_rollout_ref.rollout.val_kwargs.n=8",
        "actor_rollout_ref.rollout.val_kwargs.temperature=0.6",
        "actor_rollout_ref.rollout.val_kwargs.top_p=0.95",
        "actor_rollout_ref.rollout.val_kwargs.do_sample=True",
        "++trainer.validation_pipeline=True",
        "reward_model.enable=False",
        "reward_model.use_reward_loop=False",
    } <= set(args)


def preflight():
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    completed = STUDY / "sdpo"
    planned = read(STUDY / "preflight_passed.json")
    input_stats = read(STUDY / "reference_study.json")["input_file_stats"]
    snapshot = STUDY / "source_snapshot.json"
    snapshot_hash = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert snapshot_hash == planned["snapshot_sha256"]
    snapshot_files = read(snapshot)["source_sha256"]
    for key in ("experiments/continual/warmup_ab_evaluate.py", "verl/trainer/ppo/ray_trainer.py",
                "verl/trainer/ppo/reward.py", "verl/trainer/ppo/validation_pipeline.py"):
        assert hashlib.sha256((SOURCE / key).read_bytes()).hexdigest() == snapshot_files[key], key

    manifest = {"training_job": 705318, "snapshot_sha256": snapshot_hash,
                "cpus": CPUS, "gpus": GPUS, "answer_limit": MAX_RESPONSE, "stages": {}}
    for stage, (index, steps) in STAGES.items():
        model = completed / "hf_models" / f"{index:02d}-{stage}-raw"
        assert read(completed / f"{stage}_step{steps}_export.json")["model"] == str(model)
        shards = set(read(model / "model.safetensors.index.json")["weight_map"].values())
        assert shards and all((model / shard).stat().st_size > 0 for shard in shards), model
        assert (model / "config.json").is_file() and (model / "tokenizer.json").is_file(), model
        groups = {}
        for group, spec in planned["stages"][stage]["evaluation"].items():
            audit = STUDY / "audit/evaluation" / stage / group
            previous = completed / "evaluation" / stage / group
            prior_plan, = read((previous if (previous / "plan.json").is_file() else audit) / "plan.json")
            for path in spec["files"]:
                current = Path(path).stat()
                assert input_stats[path] == {"size": current.st_size, "mtime_ns": current.st_mtime_ns}, path
            counts = spec["counts"]
            assert counts == prior_plan["counts"], (stage, group, counts)
            assert prior_plan["val_files"] == spec["files"], (stage, group)
            scoring_cpus = 8 if (stage, group) == ("code", "other") else 0
            workers = 4 if scoring_cpus else 2
            previous_argv = read(audit / "full_test/invocation.json")
            overrides = {
                "actor_rollout_ref.model.path": str(model),
                "data.max_prompt_length": str(prior_plan["max_prompt_length"]),
                "data.max_response_length": str(MAX_RESPONSE),
                "max_model_len": str(prior_plan["max_prompt_length"] + MAX_RESPONSE),
                "ray_kwargs.ray_init.num_cpus": str(CPUS),
                "++trainer.validation_reward_num_workers": str(workers),
                "trainer.validation_data_dir": str(RUN / "evaluation" / stage / group / "full_test"),
                "trainer.default_local_dir": str(RUN / "evaluation" / stage / group / "runtime/full_test"),
            }
            argv = [f"{key}={overrides[key]}" if key in overrides else arg
                    for arg in previous_argv[5:] for key, _, _ in [arg.partition("=")]]
            assert_sampling(argv)
            with initialize_config_dir(config_dir=str(SOURCE / "verl/trainer/config"), version_base=None):
                config = compose(config_name=previous_argv[4], overrides=argv)
                OmegaConf.resolve(config)
            assert config.data.max_response_length == MAX_RESPONSE
            assert config.actor_rollout_ref.model.path == str(model)
            assert config.trainer.validation_reward_num_workers == workers
            assert config.ray_kwargs.ray_init.num_cpus == CPUS and config.trainer.n_gpus_per_node == GPUS
            groups[group] = dict(spec, workers=workers, scoring_cpus=scoring_cpus,
                                 questions=sum(counts.values()), generations=8 * sum(counts.values()))
        manifest["stages"][stage] = {"steps": steps, "model": str(model), "groups": groups}
        print(f"PREFLIGHT {stage}: {sum(g['questions'] for g in groups.values())} questions, "
              f"{sum(g['generations'] for g in groups.values())} generations, answer_limit={MAX_RESPONSE}", flush=True)
    write_json(RUN / "preflight.json", manifest)


def run_group(command, env, metrics):
    for attempt in (1, 2):
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as stderr:
            result = subprocess.run(command, cwd=SOURCE, env=env, stderr=stderr)
            stderr.seek(0)
            port_collision = False
            for line in stderr:
                sys.stderr.write(line)
                if "EADDRINUSE" in line and "server socket has failed to listen" in line:
                    port_collision = True
        if result.returncode == 0:
            return
        if attempt == 2 or not port_collision or metrics.exists():
            result.check_returncode()
        print("Torch distributed port collision. Retrying this group with a fresh Ray process.", flush=True)


def score_group(stage, model, group, spec):
    root = RUN / "evaluation" / stage / group
    output = root / "full_test"
    metrics = output / "0.metrics.json"
    save_rollouts = stage in {"tool", "code"}
    if not metrics.is_file():
        env = dict(os.environ, CODE_REWARD_MAX_CONCURRENCY="2", SDPO_CODE_EVAL_SCORING_CPUS="0")
        if spec["scoring_cpus"]:
            env.update(CODE_REWARD_MAX_CONCURRENCY="1",
                       SDPO_CODE_EVAL_SCORING_CPUS=str(spec["scoring_cpus"]))
        command = [
            sys.executable, str(SOURCE / "experiments/continual/warmup_ab_evaluate.py"),
            "--model", model, "--name", "full_test", "--output-root", str(root),
            "--slurm-resources", "--agent-loop-workers", str(GPUS // 2),
            "--validation-reward-workers", str(spec["workers"]),
            "--max-response-length", str(MAX_RESPONSE),
            "--scorer", str(SOURCE / "verl/utils/reward_score/feedback/__init__.py"),
            "--val-files", *spec["files"],
        ]
        if save_rollouts:
            command.append("--dump-generations")
        run_group(command, env, metrics)

    plan, = read(root / "plan.json")
    result = read(metrics)
    invocation = read(output / "invocation.json")
    assert_sampling(invocation)
    assert f"data.max_response_length={MAX_RESPONSE}" in invocation
    assert f"max_model_len={plan['max_prompt_length'] + MAX_RESPONSE}" in invocation
    assert plan["max_response_length"] == MAX_RESPONSE
    assert plan["max_prompt_length"] >= plan["longest_prompt"]
    assert plan["model"] == model and plan["val_files"] == spec["files"]
    assert plan["counts"] == result["questions_by_source"] == spec["counts"]
    assert result["evaluation_kind"] == "test" and result["sampling_fraction"] == 1.0
    assert result["generations_by_source"] == {key: n * 8 for key, n in spec["counts"].items()}
    assert result["num_samples"] == spec["generations"] == plan["responses"]
    assert result["pipeline_timing"]["enabled"]
    if save_rollouts:
        assert "trainer.validation_dump_generations=True" in invocation
        parquet = output / "0.parquet"
        if parquet.is_file():
            import pyarrow.parquet as pq

            assert pq.read_metadata(parquet).num_rows == spec["generations"], parquet
        else:
            # The archived trainer writes one JSON record per generated answer.
            jsonl = output / "0.jsonl"
            with jsonl.open(encoding="utf-8") as generations:
                counts = Counter(json.loads(row)["data_source"] for row in generations)
            assert counts == result["generations_by_source"], (jsonl, counts)
    return metrics, result


def evaluate():
    manifest = read(RUN / "preflight.json")
    assert manifest["answer_limit"] == MAX_RESPONSE
    assert hashlib.sha256((STUDY / "source_snapshot.json").read_bytes()).hexdigest() == manifest["snapshot_sha256"]
    assert int(os.environ["SLURM_CPUS_PER_TASK"]) == CPUS
    assert int(os.environ["SLURM_GPUS_ON_NODE"]) == GPUS
    print(f"EVAL_RESOURCES {CPUS} CPUs, {GPUS} GPUs, answer_limit={MAX_RESPONSE}", flush=True)
    results = {}
    rows = [
        "| 阶段 | " + " | ".join(BENCHMARKS) + " |",
        "| --- | " + " | ".join(["---:"] * len(BENCHMARKS)) + " |",
    ]
    for stage, details in manifest["stages"].items():
        totals, seen = Counter(), Counter()
        artifacts = {}
        for group, spec in details["groups"].items():
            print(f"START {stage}/{group}: {spec['questions']} questions, "
                  f"{spec['workers']} scoring workers, scoring_cpus={spec['scoring_cpus']}", flush=True)
            path, result = score_group(stage, details["model"], group, spec)
            artifacts[group] = str(path)
            for source, count in spec["counts"].items():
                score, = [v for k, v in result["metrics"].items() if k.endswith(f"/{source}/score/mean@8")]
                benchmark = spec["benchmarks"][source]
                totals[benchmark] += score * count
                seen[benchmark] += count
        scores = {name: 100 * totals[name] / seen[name] for name in BENCHMARKS if seen[name]}
        results[stage] = {"steps": details["steps"], "model": details["model"], "scores": scores,
                          "questions": dict(seen), "metrics": artifacts}
        write_json(RUN / "results.json", results)
        cells = [f"{scores[name]:.2f}" if name in scores else "—" for name in BENCHMARKS]
        rows.append(f"| {stage} | " + " | ".join(cells) + " |")
        write(RUN / "results.md", "\n".join(rows) + "\n")
        print(f"BOUNDARY COMPLETE {stage}: {scores}", flush=True)
    write_json(RUN / "complete.json", {"training_job": 705318, "evaluation_job": os.environ["SLURM_JOB_ID"],
                                      "answer_limit": MAX_RESPONSE, "results": str(RUN / "results.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    if parser.parse_args().preflight:
        preflight()
    else:
        evaluate()
