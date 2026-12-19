"""Compare 678254's Science10 and Science50 updates in their leading directions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import multiprocessing
import os
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

from launch import PARENT, ROOT, actor_shards, read, write

sys.path.insert(0, str(ROOT.parent.parent / "science10_direction_similarity_20261202"))
from measure_parallel import ActorSource, NumpySource, RANKS, SUFFIXES, compare, dominant


def weight_stats(early, late):
    previous_u, previous_v, _, _ = dominant(early)
    target_u, target_v, _, _ = dominant(late)
    result = {}
    for side, previous, target in (("left", previous_u, target_u), ("right", previous_v, target_v)):
        for rank in RANKS:
            a, b = previous[:, :rank], target[:, :rank]
            residual = a - b @ (b.T @ a)
            result[f"weight_{side}_rms_sin_{rank}"] = float(np.linalg.norm(residual) / math.sqrt(rank))
    return result


def measure(name):
    base, dtype0 = SOURCES["math50"].get(name)
    early, dtype10 = SOURCES["science10"].get(name)
    late, dtype50 = SOURCES["science50"].get(name)
    if dtype0 != "torch.bfloat16" or dtype10 != "torch.float32" or dtype50 != "torch.float32":
        raise ValueError(f"Unexpected input precision for {name}: {dtype0, dtype10, dtype50}")
    if base.shape != early.shape or base.shape != late.shape:
        raise ValueError(f"Tensor shape mismatch for {name}")
    early_delta = early - base
    late_delta = late - base
    metrics = compare(early_delta, late_delta, dominant(early_delta), dominant(late_delta))
    raw = weight_stats(early, late)
    if not all(math.isfinite(v) for v in (*metrics.values(), *raw.values())):
        raise ValueError(f"Nonfinite metrics for {name}")
    return dict(matrix=name, **metrics, **raw)


def summarize(rows):
    def total(key):
        return math.fsum(row[key] for row in rows)

    def averages(*keys):
        return {key: mean(row[key] for row in rows) for key in keys}

    a, b = total("src_energy"), total("ref_energy")
    result = dict(matrix_count=len(rows), science10_norm=math.sqrt(a), science50_norm=math.sqrt(b),
                  full_cosine_mean=mean(row["cosine"] for row in rows),
                  full_cosine_pooled=total("inner") / math.sqrt(a*b))
    result["rank_metrics"] = []
    for k in RANKS:
        a_top, b_top = total(f"src_top_energy_{k}"), total(f"ref_top_energy_{k}")
        result["rank_metrics"].append(dict(
            rank=k,
            cosine_mean=mean(row[f"top_cosine_{k}"] for row in rows),
            cosine_median=median(row[f"top_cosine_{k}"] for row in rows),
            cosine_pooled=total(f"top_inner_{k}") / math.sqrt(a_top*b_top),
            left_subspace_overlap=mean(row[f"left_overlap_{k}"] for row in rows),
            right_subspace_overlap=mean(row[f"right_overlap_{k}"] for row in rows),
            science10_energy_fraction=a_top/a, science50_energy_fraction=b_top/b,
            science10_energy_in_science50_subspaces=total(f"captured_energy_{k}")/a,
            **averages(f"weight_left_rms_sin_{k}", f"weight_right_rms_sin_{k}"),
        ))
    return result


def load_sources(job):
    completed = read(ROOT / "training_complete.json")
    if completed["job_id"] != job or completed["parent_job"] != 678254 or completed["science_steps"] != 10:
        raise ValueError("Unexpected Science10 training lineage")
    if completed["evaluation"] is not False:
        raise ValueError("The Science10 training provenance is inconsistent")
    earlier = Path(completed["actor"])
    if earlier != ROOT / "checkpoints/science/global_step_10/actor":
        raise ValueError("Unexpected Science10 actor path")
    if actor_shards(earlier) != completed["shard_sizes"]:
        raise ValueError("The Science10 actor shards changed after training")
    math50 = PARENT / "sdpo/hf_models/01-math-raw"
    science50 = PARENT / "sdpo/checkpoints/science/global_step_50/actor"
    if Path(completed["math50"]) != math50 or Path(completed["science50_actor"]) != science50:
        raise ValueError("The Science50 comparison is using a different starting point")

    import torch.distributed.tensor

    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = dict(math50=pool.submit(NumpySource, math50),
                       science10=pool.submit(ActorSource, earlier),
                       science50=pool.submit(ActorSource, science50))
        sources = {name: future.result() for name, future in pending.items()}
    return sources, completed


def main():
    global SOURCES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-job", type=int, required=True)
    args = parser.parse_args()
    print("Reading three checkpoints.", flush=True)
    SOURCES, provenance = load_sources(args.train_job)
    sets = [{name for name in source.keys if name.endswith(SUFFIXES)} for source in SOURCES.values()]
    if len(sets[0]) != 252 or any(names != sets[0] for names in sets):
        raise ValueError("Expected the same 252 projection matrices in all three checkpoints")
    record_file = ROOT / "per_matrix.jsonl"
    manifest_file = ROOT / "analysis_inputs.json"
    if manifest_file.exists():
        if read(manifest_file) != provenance:
            raise ValueError("Cannot resume analysis for a different checkpoint")
    else:
        write(manifest_file, provenance)
    rows = [json.loads(line) for line in record_file.read_text().splitlines()] if record_file.exists() else []
    done = {row["matrix"] for row in rows}
    if len(done) != len(rows) or not done <= sets[0]:
        raise ValueError("Saved analysis records have unexpected matrix names")
    print(f"Checkpoint preflight complete. {len(done)}/252 matrix results available.", flush=True)
    names = sorted(sets[0] - done)
    if names:
        with multiprocessing.get_context("fork").Pool(min(len(os.sched_getaffinity(0)), 40)) as pool:
            with record_file.open("a") as stream:
                for row in pool.imap_unordered(measure, names):
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    rows.append(row)
                    if len(rows) % 12 == 0:
                        print(f"Completed {len(rows)}/252 matrices.", flush=True)

    if {row["matrix"] for row in rows} != sets[0] or len(rows) != 252:
        raise ValueError("Incomplete analysis results")
    rows.sort(key=lambda r: r["matrix"])
    temporary = ROOT / "per_matrix.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(ROOT / "per_matrix.csv")
    summary = dict(**provenance, **summarize(rows))
    write(ROOT / "summary.json", summary)
    print(json.dumps(summary["rank_metrics"], indent=2), flush=True)
    print("ANALYSIS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
