"""Regenerate the ToolUse test outputs using job 673964's archived evaluation."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

from rescore import summarize


PROJECT = Path("/share/home/dengkn/SDPO_SVC")
PARENT = PROJECT / "outputs/two_sdpo_experiments/study-20261116-m10s10-m50s50/tail-668980-t50-c20"
SOURCE = PROJECT / "outputs/lora_group_weights/tail-668542-tool50-code20-20261116/evaluation_source"
DATASET = PROJECT / "datasets/tooluse/test.parquet"
LABELS = ("03-tool", "04-code")
QUESTIONS = 68
RESPONSES = 8
ROOT = Path(__file__).resolve().parent


def plan(root):
    from hydra import compose, initialize_config_dir
    from pyarrow.parquet import read_metadata

    boundary = json.loads((PARENT / "evaluation_complete.json").read_text())
    manifest = json.loads((PARENT.parent / "reference_study.json").read_text())
    assert boundary["job_id"] == "673964"
    stat = DATASET.stat()
    assert manifest["input_file_stats"][str(DATASET)] == dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    assert read_metadata(DATASET).num_rows == QUESTIONS
    plans = {}
    for label in LABELS:
        metrics_path = Path(boundary["metrics"][label])
        metrics = json.loads(metrics_path.read_text())
        invocation = json.loads(metrics_path.with_name("invocation.json").read_text())
        assert invocation[1:5] == ["-m", "verl.trainer.main_ppo", "--config-name", "baseline_grpo"]
        options = dict(arg.split("=", 1) for arg in invocation[5:])
        model = PARENT / "hf_models" / label
        index = json.loads((model / "model.safetensors.index.json").read_text())
        assert all((model / part).stat().st_size > 0 for part in set(index["weight_map"].values()))
        assert options["actor_rollout_ref.model.path"] == str(model)
        assert str(DATASET) in json.loads(options["data.val_files"])
        original_scorer = Path(options["custom_reward_function.path"]).with_name("tooluse.py")
        assert hashlib.sha256(original_scorer.read_bytes()).hexdigest() == (
            "7220eccc7792e2f7d24579735990d549c561606f0769ba263edb5584f7d79214"
        )
        output = root / label
        options.update({
            "data.val_files": json.dumps([str(DATASET)]),
            "trainer.validation_dump_generations": "True",
            "trainer.validation_data_dir": str(output),
            "trainer.default_local_dir": str(root / "runtime" / label),
        })
        overrides = [f"{key}={value}" for key, value in options.items()]
        with initialize_config_dir(version_base=None, config_dir=str(SOURCE / "verl/trainer/config")):
            cfg = compose(config_name="baseline_grpo", overrides=overrides)
        rollout = cfg.actor_rollout_ref.rollout
        assert cfg.trainer.val_only and cfg.trainer.validation_dump_generations
        assert cfg.trainer.n_gpus_per_node == rollout.tensor_model_parallel_size == 2
        assert cfg.ray_kwargs.ray_init.num_cpus == 16
        assert cfg.data.max_response_length == 8192 and cfg.data.max_prompt_length == 2816
        assert rollout.val_kwargs.n == RESPONSES and rollout.val_kwargs.temperature == 0.6
        assert rollout.val_kwargs.top_p == 0.95 and rollout.val_kwargs.do_sample
        plans[label] = dict(command=[sys.executable, *invocation[1:5], *overrides],
                            scorer=str(original_scorer), output=str(output),
                            historical_score=metrics["metrics"]["val-core/tooluse/acc/mean@8"],
                            historical_format_error=metrics["metrics"]["val-aux/tooluse/incorrect_format/mean@8"])
        print(f"VERIFIED {label}: {QUESTIONS} ToolUse questions, {RESPONSES} responses each", flush=True)
    return plans


def run(plans):
    assert int(os.environ["SLURM_GPUS_ON_NODE"]) == 2
    assert int(os.environ["SLURM_CPUS_PER_TASK"]) == 16
    summaries = {}
    for label, entry in plans.items():
        output = Path(entry["output"])
        output.mkdir()
        (output / "invocation.json").write_text(json.dumps(entry["command"], indent=2) + "\n")
        print(f"START TOOLUSE TEST {label}", flush=True)
        subprocess.run(entry["command"], cwd=SOURCE, check=True)
        metrics = json.loads((output / "0.metrics.json").read_text())
        assert metrics["num_questions"] == QUESTIONS and metrics["num_samples"] == QUESTIONS * RESPONSES
        assert metrics["questions_by_source"] == {"tooluse": QUESTIONS}
        original = runpy.run_path(entry["scorer"])["compute_score"]
        result = summarize(output / "0.jsonl", original, QUESTIONS)
        result["historical_score"] = entry["historical_score"]
        result["historical_format_error"] = entry["historical_format_error"]
        (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        summaries[label] = result
        print(f"COMPLETE {label} {json.dumps(result)}", flush=True)
    (ROOT / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    plans = plan(ROOT)
    marker = ROOT / "preflight.json"
    if args.preflight_only:
        marker.write_text(json.dumps(plans, indent=2) + "\n")
    else:
        assert json.loads(marker.read_text()) == plans
        run(plans)
