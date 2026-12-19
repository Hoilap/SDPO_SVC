"""Compare dominant Science10 update directions with Science50 and Math50."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
sys.path.insert(0, str(OUT.parent / "cross" / "math_science_cross_20261129"))
from measure_equal_step_geometry import NumpySource

RUNS = OUT / "science10_alignment_rerun_20261129"
MATH_BASE = OUT.parent.parent / "model/Qwen3-4B-Instruct-2507"
RANKS = (1, 8, 32, 64)
SUFFIXES = tuple(f"{kind}_proj.weight" for kind in ("q", "k", "v", "o", "gate", "up", "down"))
ARMS = {
    "grpo_lr1e6": (680939, "grpo_tail668499/study-20261115-s50-t50-c20/grpo",
                    "r_free_compare_20261128/668499/fp32_projections"),
    "sdpo_lr1e6": (681998, "sdpo_full/study-20261117-lr1e6-m50-s50-t50-c20/sdpo",
                    "r_free_compare_20261128/669355-50/fp32_projections"),
    "sst_lr1e5": (681999, "sdpo_sst_refresh10/study-20261119-m50-s50/sdpo",
                   "r_free_20261127/fp32_projections"),
    "sdpo_lr1e5": (682000, "two_sdpo_experiments/study-20261116-m10s10-m50s50/m50-s50", None),
}


class ActorSource:
    def __init__(self, checkpoint):
        import torch

        paths = sorted(checkpoint.glob("model_world_size_4_rank_*.pt"))
        if len(paths) != 4:
            raise ValueError(f"Expected four actor shards in {checkpoint}")
        load = partial(torch.load, mmap=True, map_location="cpu", weights_only=False)
        with ThreadPoolExecutor(max_workers=len(paths)) as pool:
            self.shards = list(pool.map(load, paths))
        self.keys = set(self.shards[0])
        if any(set(shard) != self.keys for shard in self.shards):
            raise ValueError(f"Inconsistent actor shards in {checkpoint}")

    def get(self, name):
        parts = [shard[name] for shard in self.shards]
        first = parts[0]
        if len(first.placements) != 1 or any(t.placements != first.placements for t in parts):
            raise ValueError(f"Inconsistent actor placement for {name}")
        placement = first.placements[0]
        if not placement.is_shard(0):
            raise ValueError(f"Unexpected actor placement for {name}: {placement}")
        array = np.concatenate([t.to_local().numpy() for t in parts])
        if array.shape != tuple(first.shape) or array.dtype != np.float32:
            raise ValueError(f"Unexpected shape or dtype for {name}")
        return array.astype(np.float64), "torch.float32"


def energy(x):
    return float(np.einsum("ij,ij->", x, x))


def dominant(delta):
    size = min(delta.shape)
    k = max(RANKS)
    tall = delta.shape[0] >= delta.shape[1]
    short = delta if tall else delta.T
    gram = short.T @ short
    values, vectors = eigh(gram, subset_by_index=(size - k - 1, size - 1), driver="evr",
                           check_finite=False)
    values = values[::-1]
    if values[k-1] <= 0 or not np.isfinite(values).all():
        raise ValueError("Top-rank update basis is numerically singular")
    sigma = np.sqrt(values[:k])
    vectors = vectors[:, ::-1][:, :k]
    long_vectors = (short @ vectors) / sigma
    if not np.allclose(long_vectors.T @ long_vectors, np.eye(k), atol=1e-7, rtol=0):
        # Direct SVD avoids squaring the condition number for near-null directions.
        from scipy.linalg import svd

        u, s, vh = svd(delta, full_matrices=False, check_finite=False)
        return u[:, :k], vh[:k].T, s[:k], s[1:k+1]
    u, v = (long_vectors, vectors) if tall else (vectors, long_vectors)
    return u, v, sigma, np.sqrt(np.maximum(values[1:], 0))


def compare(delta, ref, src_basis, ref_basis):
    u, v, s, next_s = src_basis
    ur, vr, sr, next_sr = ref_basis
    left, right = u.T @ ur, v.T @ vr
    inners = left * right * s[:, None] * sr[None, :]
    ref_projected = ur.T @ delta @ vr
    a_energy, b_energy = energy(delta), energy(ref)
    inner = float(np.einsum("ij,ij->", delta, ref))
    result = dict(src_energy=a_energy, ref_energy=b_energy, inner=inner,
                  cosine=inner / math.sqrt(a_energy*b_energy))
    for k in RANKS:
        src_top, ref_top = float(s[:k] @ s[:k]), float(sr[:k] @ sr[:k])
        top_inner = float(inners[:k, :k].sum())
        result.update({
            f"left_overlap_{k}": energy(left[:k, :k])/k,
            f"right_overlap_{k}": energy(right[:k, :k])/k,
            f"top_inner_{k}": top_inner,
            f"top_cosine_{k}": top_inner/math.sqrt(src_top*ref_top),
            f"src_top_energy_{k}": src_top,
            f"ref_top_energy_{k}": ref_top,
            f"captured_energy_{k}": energy(ref_projected[:k, :k]),
            f"src_boundary_gap_{k}": float(1-next_s[k-1]/s[k-1]),
            f"ref_boundary_gap_{k}": float(1-next_sr[k-1]/sr[k-1]),
        })
    return result


def measure(task):
    arm, name = task
    sources = SOURCES[arm]
    arrays = {key: source.get(name) for key, source in sources.items()}
    weights = {key: value[0] for key, value in arrays.items()}
    if len({w.shape for w in weights.values()}) != 1 or not all(np.isfinite(w).all() for w in weights.values()):
        raise ValueError(f"Incompatible weights for {arm} {name}")
    d10 = weights["science10"] - weights["science0"]
    refs = {"science50": weights["science50"] - weights["science0"],
            "math50": weights["math50"] - weights["base"]}
    d10_basis = dominant(d10)
    return [dict(arm=arm, matrix=name, ref=label, shape=list(d10.shape),
                 **compare(d10, ref, d10_basis, dominant(ref))) for label, ref in refs.items()]


def prepare(arm, initial, long_study, math_path):
    run = RUNS / arm
    train = json.loads((run / "preflight_passed.json").read_text())
    previous = OUT / long_study
    job = json.loads((run / "started.json").read_text())["job_id"]
    if int(job) != initial:
        raise ValueError(f"Wrong Science10 source job for {arm}: {job}")
    science0 = Path(train["initial_model"])
    if math_path:
        s10 = run / "checkpoints/science/global_step_10/actor"
        s50 = previous / "checkpoints/science/global_step_50/actor"
        paths = dict(science10=s10, science50=s50, science0=science0, math50=OUT / math_path, base=MATH_BASE)
    else:
        s10 = Path(json.loads((run / "training_complete.json").read_text())["model"])
        s50 = previous / "hf_models/02-science"
        paths = dict(science10=s10, science50=s50, science0=science0, math50=science0, base=MATH_BASE)
    sources = {key: (ActorSource(path) if path.name == "actor" else NumpySource(path))
               for key, path in paths.items()}
    provenance = dict(job=job, paths={key: str(path) for key, path in paths.items()},
                      training=train["training_config"])
    return sources, provenance


def summarize(rows):
    summary = {}
    for arm in ARMS:
        for ref in ("science50", "math50"):
            selected = [x for x in rows if x["arm"] == arm and x["ref"] == ref]
            if not selected:
                continue
            if len(selected) != 252 or len({r["matrix"] for r in selected}) != 252:
                raise ValueError(f"Incomplete results for {arm} vs {ref}")

            def total(key):
                return math.fsum(x[key] for x in selected)

            def average(key):
                return total(key)/len(selected)

            s = dict(src_norm=math.sqrt(total("src_energy")), ref_norm=math.sqrt(total("ref_energy")),
                     cosine_mean=average("cosine"),
                     cosine_pooled=total("inner")/math.sqrt(total("src_energy")*total("ref_energy")))
            for k in RANKS:
                a, b = total(f"src_top_energy_{k}"), total(f"ref_top_energy_{k}")
                s.update({f"left_{k}": average(f"left_overlap_{k}"),
                          f"right_{k}": average(f"right_overlap_{k}"),
                          f"top_mean_{k}": average(f"top_cosine_{k}"),
                          f"top_pooled_{k}": total(f"top_inner_{k}")/math.sqrt(a*b),
                          f"captured_{k}": total(f"captured_energy_{k}")/total("src_energy"),
                          f"src_fraction_{k}": a/total("src_energy"),
                          f"ref_fraction_{k}": b/total("ref_energy")})
            summary.setdefault(arm, {})[ref] = s
    return summary


def main():
    global SOURCES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print("Numerical libraries loaded. Starting checkpoint preflight.", flush=True)
    from torch.distributed.tensor import DTensor

    SOURCES = {}
    provenance = {}
    jobs = []
    if DTensor is None:
        raise RuntimeError("PyTorch DTensor support is missing")
    with ThreadPoolExecutor(max_workers=len(args.arm)) as pool:
        pending = {arm: pool.submit(prepare, arm, *ARMS[arm]) for arm in args.arm}
        for arm, future in pending.items():
            sources, provenance[arm] = future.result()
            SOURCES[arm] = sources
            sets = [{n for n in source.keys if n.endswith(SUFFIXES)} for source in sources.values()]
            if len(sets[0]) != 252 or any(s != sets[0] for s in sets):
                raise ValueError(f"Unexpected projection weights for {arm}")
            jobs.extend((arm, name) for name in sorted(sets[0]))
            print(f"Checkpoint preflight complete for {arm}", flush=True)
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    rows = []
    workers = min(len(os.sched_getaffinity(0)), 48)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for index, result in enumerate(pool.imap_unordered(measure, jobs), 1):
            rows.extend(result)
            if index % 36 == 0:
                print(f"Completed {index}/{len(jobs)} matrix sets", flush=True)
    rows.sort(key=lambda r: (r["arm"], r["ref"], r["matrix"]))
    with (args.output / "per_matrix.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(summarize(rows), indent=2, allow_nan=False) + "\n")
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
