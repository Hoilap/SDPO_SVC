"""Measure the dispersion of three original FP32 Math50 updates."""

import csv
import math
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent
CROSS = ROOT.parent / "math_science_cross_20261129"
sys.path.insert(0, str(CROSS))
from measure_equal_step_geometry import NumpySource


def rank_metrics(delta):
    import numpy as np
    from scipy.linalg import eigvalsh

    short = delta if delta.shape[0] <= delta.shape[1] else delta.T
    gram = short @ short.T
    energy = eigvalsh(gram, driver="evd", check_finite=False)[::-1]
    if energy[0] <= 0 or energy[-1] < -1e-10 * energy[0]:
        raise ValueError("Unexpected spectrum for a nonzero update")
    energy = np.maximum(energy, 0)
    total = float(energy.sum())
    direct_total = float(np.einsum("ij,ij->", delta, delta))
    if not math.isclose(total, direct_total, rel_tol=1e-10):
        raise ValueError("Singular-value energy does not match update Frobenius energy")
    ranks = {}
    for percentage in (10, 1, 0.1):
        threshold = percentage / 100
        ranks[f"relative_rank_{percentage:g}pct"] = int(np.count_nonzero(energy >= threshold**2 * energy[0]))
    cumulative = np.cumsum(energy) / total
    for percentage in (50, 90, 95, 99):
        ranks[f"energy_rank_{percentage}pct"] = int(np.searchsorted(cumulative, percentage / 100)) + 1
    p = energy[energy > 0] / total
    return dict(rank_slots=len(energy), update_energy=total, top1_sigma=math.sqrt(energy[0]),
                top1pct_energy=float(cumulative[math.ceil(len(energy) / 100)-1]),
                stable_rank=float(total / energy[0]), entropy_rank=float(np.exp(-np.sum(p * np.log(p)))),
                **ranks)


def measure(name):
    base, _ = BASE.get(name)
    rows = []
    for method, model in MODELS.items():
        trained, dtype = model.get(name)
        if dtype != "torch.float32" or trained.shape != base.shape:
            raise ValueError(f"Inconsistent checkpoint tensor for {method} {name}")
        rows.append(dict(method=method, matrix=name, projection=name.split(".")[-2],
                         math_lr=CONFIG[method]["math_lr"], **rank_metrics(trained - base)))
    return rows


def write_table(path, rows):
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def summarize(rows, method, projection):
    result = dict(method=method, projection=projection, math_lr=rows[0]["math_lr"], matrix_count=len(rows),
                  update_frobenius=math.sqrt(math.fsum(row["update_energy"] for row in rows)))
    keys = [key for key in rows[0] if key.endswith("rank") or key.startswith(("energy_rank", "relative_rank"))]
    for key in keys:
        result[f"{key}_mean"] = statistics.mean(row[key] for row in rows)
        result[f"{key}_median"] = statistics.median(row[key] for row in rows)
        result[f"{key}_normalized_mean"] = statistics.mean(row[key] / row["rank_slots"] for row in rows)
    return result


def main():
    global BASE, MODELS, CONFIG
    import json

    BASE = NumpySource(json.loads((CROSS / "inputs.json").read_text())["base"])
    with (CROSS / "math50_fp32_geometry.csv").open() as stream:
        CONFIG = {row["math_method"]: row for row in csv.DictReader(stream)}
    MODELS = {method: NumpySource(row["model_path"]) for method, row in CONFIG.items()}
    expected = MODELS["grpo"].keys
    if len(expected) != 252 or any(model.keys != expected for model in MODELS.values()) or not expected <= BASE.keys:
        raise ValueError("The three checkpoints must cover the same 252 projection matrices")
    with mp.get_context("fork").Pool(min(32, len(os.sched_getaffinity(0)))) as workers:
        rows = []
        for i, batch in enumerate(workers.imap_unordered(measure, sorted(expected)), 1):
            rows.extend(batch)
            if i % 36 == 0:
                print(f"RANK SPECTRA {i}/252", flush=True)
    rows.sort(key=lambda row: (row["method"], row["matrix"]))
    write_table(ROOT / "per_matrix.csv", rows)
    methods = tuple(MODELS)
    projections = sorted({row["projection"] for row in rows})
    results = []
    for method in methods:
        for projection in ["all", *projections]:
            selected = [row for row in rows if row["method"] == method and
                        (projection == "all" or row["projection"] == projection)]
            assert len(selected) == (252 if projection == "all" else 36)
            results.append(summarize(selected, method, projection))
    write_table(ROOT / "summary.csv", results)
    print("RANK SPECTRA COMPLETE", flush=True)


if __name__ == "__main__":
    main()
