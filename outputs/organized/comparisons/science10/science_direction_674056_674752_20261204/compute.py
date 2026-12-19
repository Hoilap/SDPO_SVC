"""Compare Science10 and Science50 increments for gradient-rescaled SDPO."""
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
sys.path.insert(0, str(OUT / "seq_js_sdpo_678254_science10_20261203"))
from measure import NumpySource, RANKS, SUFFIXES, compare, dominant, summarize, weight_stats

STUDY = OUT / "two_sdpo_experiments/study-20261116-m10s10-m50s50"
BRANCHES = ((10, "674056", "674056"), (50, "673997", "674752"))


def measure(name):
    weights = {}
    deltas = {}
    for steps, _, _ in BRANCHES:
        start, start_dtype = SOURCES[steps]["math"].get(name)
        end, end_dtype = SOURCES[steps]["science"].get(name)
        if start.shape != end.shape or start_dtype != "torch.float32" or end_dtype != "torch.float32":
            raise ValueError(f"Expected matching FP32 tensors for {steps=} {name}")
        weights[steps] = end
        deltas[steps] = end - start

    a, b = deltas[10], deltas[50]
    if a.shape != b.shape:
        raise ValueError(f"Shape differs between lineages for {name}")
    return dict(matrix=name, **compare(a, b, dominant(a), dominant(b)),
                **weight_stats(weights[10], weights[50]))


def collect_sources():
    import yaml

    sources, provenance = {}, {}
    for steps, lineage_job, science_job in BRANCHES:
        run = STUDY / f"rescaling-g1p1-m{steps}-s{steps}-20261119"
        completed = json.loads((run / "complete.json").read_text())
        if completed["job_id"] != lineage_job or completed.get("completion_job_id", lineage_job) != science_job:
            raise ValueError(f"Unexpected lineage for {run}")
        paths = {stage: Path(completed["stages"][stage]["model"]) for stage in ("math", "science")}
        config_path = run / "audit/science_config.yaml"
        config = yaml.safe_load(config_path.read_text())
        if config["trainer"]["total_training_steps"] != steps:
            raise ValueError(f"Unexpected Science step count for {run}")
        actor = config["actor_rollout_ref"]
        if Path(actor["model"]["path"]) != paths["math"]:
            raise ValueError(f"Unexpected Science starting checkpoint for {run}")
        sources[steps] = {stage: NumpySource(path) for stage, path in paths.items()}
        provenance[str(steps)] = dict(lineage_job=int(lineage_job), science_job=int(science_job),
                                      math_step=steps, science_step=steps, science_lr=actor["actor"]["optim"]["lr"],
                                      data_seed=config["data"]["seed"], math=str(paths["math"]),
                                      science=str(paths["science"]), storage_dtype="FP32",
                                      index_sha256={stage: hashlib.sha256((p / "model.safetensors.index.json")
                                                                          .read_bytes()).hexdigest()
                                                    for stage, p in paths.items()})
    return sources, provenance


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def main():
    global SOURCES
    print("Checking Science10 and Science50 input lineages.", flush=True)
    SOURCES, provenance = collect_sources()
    expected = [{name for name in source.keys if name.endswith(SUFFIXES)}
                for branch in SOURCES.values() for source in branch.values()]
    if len(expected[0]) != 252 or any(names != expected[0] for names in expected):
        raise ValueError("Expected the same 252 projection matrices in each checkpoint")
    manifest = ROOT / "inputs.json"
    if manifest.exists() and json.loads(manifest.read_text()) != provenance:
        raise ValueError("Existing records were computed from different checkpoints")
    write_json(manifest, provenance)

    records = ROOT / "per_matrix.jsonl"
    rows = [json.loads(line) for line in records.read_text().splitlines()] if records.exists() else []
    done = {r["matrix"] for r in rows}
    if len(done) != len(rows) or not done <= expected[0]:
        raise ValueError("Invalid saved matrix records")
    names = sorted(expected[0] - done, key=lambda n: (int(n.split(".")[2]), n))
    if names:
        workers = min(len(os.sched_getaffinity(0)), 48)
        print(f"Preflight passed, {len(done)}/252 complete, {workers} workers.", flush=True)
        with multiprocessing.get_context("fork").Pool(workers) as pool, records.open("a") as file:
            for row in pool.imap_unordered(measure, names):
                file.write(json.dumps(row, allow_nan=False) + "\n")
                file.flush()
                rows.append(row)
                if len(rows) % 18 == 0:
                    print(f"{len(rows)}/252 matrices complete.", flush=True)
    if len(rows) != 252 or {r["matrix"] for r in rows} != expected[0]:
        raise ValueError("Incomplete matrix coverage")
    rows.sort(key=lambda r: (int(r["matrix"].split(".")[2]), r["matrix"]))
    metrics = summarize(rows)
    temporary = ROOT / "per_matrix.tmp"
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(ROOT / "per_matrix.csv")
    write_json(ROOT / "summary.json",
               dict(analysis_job=int(os.environ["SLURM_JOB_ID"]), checkpoints=provenance, **metrics))
    for result in metrics["rank_metrics"]:
        print(f"Rank {result['rank']}: {result['cosine_mean']:.8f}", flush=True)
    print("ANALYSIS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
