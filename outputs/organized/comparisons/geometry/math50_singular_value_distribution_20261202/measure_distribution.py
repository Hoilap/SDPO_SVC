"""Measure population variance and quantiles of the original Math50 update spectra."""

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
CROSS = ROOT.parent / "math_science_cross_20261129"
sys.path.insert(0, str(CROSS))
from measure_equal_step_geometry import NumpySource


def quantile(sorted_values, probability):
    index = probability * (len(sorted_values) - 1)
    lower = math.floor(index)
    fraction = index - lower
    return (1 - fraction) * sorted_values[lower] + fraction * sorted_values[math.ceil(index)]


def statistics(singular_values):
    ordered = sorted(map(float, singular_values))
    count = len(ordered)
    mean = math.fsum(ordered) / count
    if not math.isfinite(mean) or mean <= 0 or ordered[0] < 0:
        raise ValueError("Expected a finite, nonzero singular spectrum")
    variance = math.fsum((value - mean) ** 2 for value in ordered) / count
    maximum = ordered[-1]
    return dict(
        slots=count, sigma_mean=mean, sigma_variance=variance, sigma_std=math.sqrt(variance),
        sigma_cv=math.sqrt(variance) / mean, sigma_relative_variance=variance / mean**2,
        sigma_max=maximum,
        **{f"sigma_p{p}_over_max": quantile(ordered, p / 100) / maximum for p in (10, 25, 50, 75, 90, 99)},
        measured_energy=math.fsum(value**2 for value in ordered),
    )


def spectrum(delta):
    import numpy as np
    from scipy.linalg import eigvalsh

    short = delta if delta.shape[0] <= delta.shape[1] else delta.T
    values = eigvalsh(short @ short.T, driver="evd", check_finite=False)
    if values[-1] <= 0 or values[0] < -1e-10 * values[-1]:
        raise ValueError("Invalid FP64 Gram spectrum")
    return np.sqrt(np.maximum(values, 0))


def measure(matrix):
    base, _ = BASE.get(matrix)
    results = []
    for method, model in MODELS.items():
        trained, dtype = model.get(matrix)
        assert dtype == "torch.float32" and trained.shape == base.shape
        delta = trained - base
        result = statistics(spectrum(delta))
        assert math.isclose(result["measured_energy"], float((delta * delta).sum()), rel_tol=1e-10)
        results.append(dict(scope="full", method=method, matrix=matrix, **result))
    return results


def write_csv(path, rows):
    stage = path.with_suffix(".tmp")
    with stage.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stage.replace(path)


def write_full():
    global BASE, MODELS

    BASE = NumpySource(json.loads((CROSS / "inputs.json").read_text())["base"])
    with (CROSS / "math50_fp32_geometry.csv").open() as stream:
        MODELS = {row["math_method"]: NumpySource(row["model_path"]) for row in csv.DictReader(stream)}
    names = sorted(MODELS["grpo"].keys)
    if len(names) != 252 or any(model.keys != set(names) for model in MODELS.values()) or not set(names) <= BASE.keys:
        raise ValueError("Expected the same 252 projection matrices for all models")
    results = []
    with mp.get_context("fork").Pool(min(32, len(os.sched_getaffinity(0)))) as workers:
        for i, rows in enumerate(workers.imap_unordered(measure, names), 1):
            results.extend(rows)
            if i % 36 == 0:
                print(f"FULL SPECTRA {i}/252", flush=True)
    results.sort(key=lambda row: (row["method"], row["matrix"]))
    write_csv(ROOT / "full_per_matrix.csv", results)
    print("FULL SPECTRA COMPLETE", flush=True)


def free_rows():
    archive = ROOT.parent / "r_free_compare_20261128/results.json"
    raw = json.loads(archive.read_text())
    checkpoints = {"668499": "grpo", "669355-50": "sdpo", "674031": "sst"}
    results = []
    for row in raw["matrices"]:
        method = checkpoints[row["checkpoint"]]
        metrics = row["FP32"]
        assert metrics["status"] == "computed"
        values = statistics(metrics["free_singular_values"])
        assert values["slots"] == metrics["free_rank_slots"] == (min(row["shape"]) + 99) // 100
        assert math.isclose(values["measured_energy"], metrics["free_energy"], rel_tol=1e-12)
        results.append(dict(scope="fixed_base_free_block", method=method, matrix=row["matrix"], **values))
    return sorted(results, key=lambda row: (row["method"], row["matrix"]))


def summarize(include_full):
    groups = free_rows()
    if include_full:
        with (ROOT / "full_per_matrix.csv").open() as stream:
            groups += [{k: (v if k in ("scope", "method", "matrix") else float(v)) for k, v in r.items()}
                       for r in csv.DictReader(stream)]
    write_csv(ROOT / "per_matrix.csv", groups)
    metrics = list(groups[0])[3:]
    summary = []
    groups_by_scope = sorted({row["scope"] for row in groups})
    methods = ("grpo", "sdpo", "sst")
    for scope in groups_by_scope:
        for method in methods:
            selected = [row for row in groups if row["scope"] == scope and row["method"] == method]
            assert len(selected) == len({row["matrix"] for row in selected}) == 252
            result = dict(scope=scope, method=method, matrix_count=len(selected))
            for key in metrics:
                values = [row[key] for row in selected]
                result[f"{key}_mean"] = math.fsum(values) / len(values)
                result[f"{key}_median"] = median(values)
            summary.append(result)
    write_csv(ROOT / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("full", "summarize", "free"))
    phase = parser.parse_args().phase
    if phase == "full":
        write_full()
    else:
        summarize(phase == "summarize")
