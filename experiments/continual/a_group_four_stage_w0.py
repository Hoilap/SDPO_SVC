"""Extend the audited A-group protocol to four tasks with zero warmup.

One shared Math job precedes two afterok continuations (SDPO and SDPO-SVC).
Run from an isolated source snapshot; never overwrite a historical experiment.
"""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from experiments.continual.math_warmup_svc import (
    calibrate, digest, training_command as reference_command, validate_model,
)


STAGES = ["math", "science", "tool", "code"]
RAY_CPUS = 16


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def command(source, root, stage, model, train, validation):
    result = reference_command(source, root, stage, model, train, validation, 42, 0)
    replacements = {
        "ray_kwargs.ray_init.num_cpus": str(RAY_CPUS),
        "data.shuffle": str(stage != "math"),
        "trainer.group_name": "a-group-four-stage-w0",
        "trainer.experiment_name": root.name + "-" + stage,
    }
    return [x.split("=", 1)[0] + "=" + replacements[x.split("=", 1)[0]]
            if x.split("=", 1)[0] in replacements else x for x in result]


def dataset_paths(project):
    math_eval = [project / "outputs/sdpo_cl_try/124450/eval_data" / (n + ".parquet")
                 for n in ["aime24", "aime25", "math500"]]
    science = [project / "datasets/sciknoweval" / s / "train.parquet"
               for s in ["biology", "chemistry", "material", "physics"]]
    train = {
        "math": [project / "datasets/cl/math/DAPO-Math-17k/data/dapo-math-17k.parquet"],
        "science": science,
        "tool": [project / "datasets/tooluse/train.parquet"],
        "code": [project / "outputs/sdpo_cl_try/124450/train_data/dolci-code.parquet"],
    }
    validation = {"math": math_eval}
    validation["science"] = math_eval + [p.with_name("test.parquet") for p in science] + [
        project / "outputs/causal_tail_seed1/118343/data/normalized/gpqa_diamond.parquet"]
    validation["tool"] = validation["science"] + [project / "datasets/tooluse/test.parquet"]
    validation["code"] = validation["tool"] + [
        project / "outputs/causal_tail_seed1/118343/data/normalized/livecodebench-v6.parquet"]
    return ({s: list(map(str, files)) for s, files in train.items()},
            {s: list(map(str, files)) for s, files in validation.items()})


def source_hashes(source):
    return {str(p.relative_to(source)): digest(p)
            for top in ["verl", "data", "experiments"]
            for p in sorted((source / top).rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}


def selection_audit(files, stage, tokenizer, apply_kwargs):
    """Stream prompt columns only; never materialize Code test suites in RAM."""
    import numpy as np
    import pyarrow.parquet as pq

    counts = [pq.read_metadata(p).num_rows for p in files]
    total = sum(counts)
    assert total >= 3000, (stage, total)
    indices = (np.arange(3000) if stage == "math" else
               np.random.default_rng(42).choice(total, size=3000, replace=False))
    wanted = set(map(int, indices))
    remaining = wanted.copy()
    retained, filtered, prompt_hash = [], [], hashlib.sha256()
    offset = 0
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=128, columns=["prompt"]):
            for local, row in enumerate(batch.to_pylist()):
                index = offset + local
                if index not in remaining:
                    continue
                prompt_hash.update(json.dumps([index, row["prompt"]], sort_keys=True,
                                              ensure_ascii=False).encode())
                length = len(tokenizer.apply_chat_template(
                    row["prompt"], add_generation_prompt=True, **apply_kwargs))
                (retained if length <= 2048 else filtered).append(index)
                remaining.remove(index)
            offset += batch.num_rows
            if not remaining:
                break
        if not remaining:
            break
    assert not remaining, (stage, len(remaining))
    assert len(retained) // 32 >= 93, (stage, len(retained))
    result = dict(files=files, rows_by_file=counts, selected_indices=indices.tolist(),
                  indices_sha256=hashlib.sha256(json.dumps(indices.tolist()).encode()).hexdigest(),
                  selected_prompt_sha256=prompt_hash.hexdigest(),
                  retained_after_prompt_filter=len(retained), filtered_indices=filtered,
                  optimizer_updates=93, full_batches_available=len(retained) // 32)
    if stage == "science":
        subjects = np.repeat(["biology", "chemistry", "material", "physics"], counts)
        result["subject_counts"] = dict(Counter(subjects[indices].tolist()))
    if stage == "math":
        rows = next(pq.ParquetFile(files[0]).iter_batches(batch_size=3000)).to_pylist()
        result["first_3000_sha256"] = hashlib.sha256(
            json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()
    return result


def preflight(source, study, project):
    from data.preflight_rl_dataset import validate_group
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer

    assert not (study / "preflight_passed.json").exists(), "Preflight already completed"
    os.environ.update(TASK="configuration-audit", EXPERIMENT="a4-w0-audit")
    reference = json.loads((study / "a_group_reference.json").read_text())
    for name, expected in reference["source_sha256"].items():
        assert digest(source / name) == expected, "A-group source changed: " + name
    base = (project / "../model/Qwen3-4B-Instruct-2507").resolve()
    validate_model(base)
    train, validation = dataset_paths(project)
    tokenizer = AutoTokenizer.from_pretrained(str(base), trust_remote_code=True)
    audit, configs = {}, {}
    for stage in STAGES:
        validate_group(stage + " train", list(map(Path, train[stage])))
        validate_group(stage + " cumulative test", list(map(Path, validation[stage])))
        cmd = command(source, study / "audit", stage, base, train[stage], validation[stage])
        with initialize_config_dir(version_base=None, config_dir=str(source / "verl/trainer/config")):
            config = compose(config_name="sdpo", overrides=cmd[5:])
        c = OmegaConf.to_container(config, resolve=True)
        actor = c["actor_rollout_ref"]["actor"]
        assert actor["optim"]["lr_warmup_steps"] == 0
        assert actor["optim"]["lr"] == 1e-5
        assert actor["optim"]["lr_scheduler_type"] == "constant"
        assert actor["policy_loss"]["loss_mode"] == "sdpo"
        assert c["data"]["seed"] == 42 and c["data"]["max_response_length"] == 2048
        # vLLM's server uses config.get("seed", 0); older RolloutConfig
        # versions do not expose an explicit seed field in the Hydra dict.
        assert c["actor_rollout_ref"]["rollout"].get("seed", 0) == 0
        assert c["ray_kwargs"]["ray_init"]["num_cpus"] == RAY_CPUS
        assert c["trainer"]["total_training_steps"] == 93
        configs[stage] = c
        audit[stage] = selection_audit(train[stage], stage, tokenizer,
                                       c["data"].get("apply_chat_template_kwargs", {}))
        print("DATA/CONFIG VERIFIED " + stage + " " + json.dumps({k:v for k,v in audit[stage].items()
              if k not in ["selected_indices", "filtered_indices"]}), flush=True)
    assert audit["math"]["first_3000_sha256"] == reference["selection"]["math_first_3000_sha256"]
    assert audit["science"]["indices_sha256"] == reference["selection"]["science_indices_sha256"]
    assert audit["science"]["subject_counts"] == reference["selection"]["science_counts"]
    stats = {p: dict(size=Path(p).stat().st_size, mtime_ns=Path(p).stat().st_mtime_ns)
             for files in list(train.values()) + list(validation.values()) for p in files}
    manifest = dict(base_model=str(base), project=str(project), source=str(source), seed=42,
                    ray_cpus=RAY_CPUS, resource_change="Slurm and Ray CPU 24 -> 16; training algorithm unchanged",
                    rollout_seed=0, warmup={s:0 for s in STAGES}, train=train,
                    validation=validation, selection=audit, input_file_stats=stats,
                    source_sha256=source_hashes(source), configurations=configs,
                    methods=["sdpo", "sdpo_svc"], shared_math=True,
                    svc=dict(rank=64, oversample=8, niter=2, alpha=1, strength=0.5, seed=0),
                    extension_policy="Tool and Code sample 3000 without replacement, seed42, before prompt filtering")
    write_json(study / "study.json", manifest)
    # Validate the same logging backend before allocating GPUs.
    from verl.utils.tracking import Tracking
    import wandb
    probe = study / "logging_probe"
    probe.mkdir(exist_ok=True)
    os.environ.update(WANDB_MODE="offline", WANDB_DIR=str(probe))
    logger = Tracking(project_name="SDPO", experiment_name="a4-w0-preflight",
                      default_backend=["console", "wandb"], config=configs["math"],
                      group_name="a-group-four-stage-w0")
    logger.log({"preflight_passed": 1}, step=0)
    wandb.finish()
    write_json(study / "preflight_passed.json", dict(source_sha256=manifest["source_sha256"],
               stages=STAGES, logging_probe="passed", a_group_math_science_selection="matched"))
    print("PREFLIGHT PASSED: A-group sources and selection match; four stages warmup=0", flush=True)


def archive_generations(directory):
    raw = directory / "0.jsonl"
    archive = directory / "0.jsonl.gz"
    temporary = archive.with_suffix(".gz.tmp")
    with raw.open("rb") as src, gzip.open(temporary, "wb", compresslevel=1) as dst:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            dst.write(block)
    h = hashlib.sha256()
    with gzip.open(temporary, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    assert h.hexdigest() == digest(raw)
    temporary.replace(archive)
    raw.unlink()


def run(source, study, method):
    assert (study / "preflight_passed.json").is_file()
    manifest = json.loads((study / "study.json").read_text())
    assert int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) >= RAY_CPUS, "Insufficient allocated CPUs"
    assert source_hashes(source) == manifest["source_sha256"], "Frozen source changed"
    for p, expected in manifest["input_file_stats"].items():
        stat = Path(p).stat()
        assert dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) == expected, "Input changed: " + p
    job = os.environ["SLURM_JOB_ID"]
    root = study / method
    root.mkdir(exist_ok=False)
    (root / "wandb").mkdir()
    os.environ.update(WANDB_MODE="offline", WANDB_DIR=str(root / "wandb"))
    write_json(root / "provenance.json", dict(job_id=job, method=method,
               study=str(study), shared_math=str(study / "shared_math/hf_models/01-math-raw")))
    current = Path(manifest["base_model"])
    stages = STAGES[:1] if method == "shared_math" else STAGES[1:]
    if method != "shared_math":
        assert (study / "shared_math/complete.json").is_file()
        current = study / "shared_math/hf_models/01-math-raw"
        validate_model(current)
    for stage in stages:
        os.environ.update(TASK=stage, EXPERIMENT="a4-w0-" + method + "-" + stage)
        cmd = command(source, root, stage, current, manifest["train"][stage], manifest["validation"][stage])
        write_json(root / (stage + "_train_command.json"), cmd)
        print("START TRAIN " + method + " " + stage + " warmup=0", flush=True)
        subprocess.run(cmd, cwd=source, check=True)
        actor = root / "checkpoints" / stage / "global_step_93/actor"
        assert actor.is_dir(), actor
        number = STAGES.index(stage) + 1
        raw = root / "hf_models" / f"{number:02d}-{stage}-raw"
        subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                        "--local_dir", str(actor), "--target_dir", str(raw)], cwd=source, check=True)
        validate_model(raw)
        if method == "sdpo_svc":
            calibrated = root / "hf_models" / f"{number:02d}-{stage}-svc"
            calibrate(Path(manifest["base_model"]), current, raw, calibrated, root, stage)
            current = calibrated
        else:
            current = raw
        name = f"{number:02d}-{stage}"
        print("START FULL TEST " + method + " " + name, flush=True)
        subprocess.run([sys.executable, str(source / "experiments/continual/a_group_four_stage_evaluate.py"),
            "--model", str(current), "--name", name, "--output-root", str(root / "evaluation"),
            "--agent-loop-workers", "2", "--dump-generations", "--scorer",
            str(source / "verl/utils/reward_score/feedback/__init__.py"), "--val-files",
            *manifest["validation"][stage]], cwd=source, check=True)
        directory = root / "evaluation" / name
        archive_generations(directory)
        subprocess.run([sys.executable, str(source / "experiments/continual/warmup_reference_nll.py"),
            "--model", str(current), "--output", str(directory / "reference_nll.json"),
            "--val-files", *manifest["validation"]["math"]], cwd=source, check=True)
        write_json(root / (stage + "_complete.json"), dict(model=str(current), step=93,
                   metrics=str(directory / "0.metrics.json")))
        print("BOUNDARY COMPLETE " + method + " " + stage, flush=True)
    write_json(root / "complete.json", dict(job_id=job, model=str(current)))
    print("COMPLETE " + method, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path("/share/home/dengkn/SDPO_SVC"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--run", choices=["shared_math", "sdpo", "sdpo_svc"])
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[2]
    if args.preflight:
        preflight(source, args.study_root.resolve(), args.project.resolve())
    else:
        run(source, args.study_root.resolve(), args.run)


if __name__ == "__main__":
    main()
