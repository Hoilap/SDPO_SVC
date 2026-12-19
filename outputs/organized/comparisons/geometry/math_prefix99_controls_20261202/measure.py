"""Measure comparable Math prefix and full-spectrum metrics for four saved checkpoints."""

import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
sys.path.insert(0, str(OUT / "math50_singular_value_distribution_20261202"))
from measure_distribution import NumpySource, spectrum, statistics, write_csv
from prefix99 import prefix99
from spectra import raw_projections

sys.path.insert(0, str(OUT / "r_free_compare_20261128"))
from measure_base_tail_energy import prepare
from free_metrics import measure as measure_free


def analyze(matrix):
    base, base_precision = BASE.get(matrix)
    free_basis = prepare(base, .99)
    records = []
    for item, source in MODELS:
        if item["kind"] == "actor":
            trained, precision = source[matrix], "torch.float32"
        else:
            trained, precision = source.get(matrix)
        assert precision == "torch.float32" and base.shape == trained.shape, matrix
        delta = trained - base
        sigmas = spectrum(delta)
        full = statistics(sigmas)
        prefix = prefix99(sigmas)
        free = measure_free(delta, free_basis)
        projected = statistics(free["free_singular_values"])
        assert math.isclose(full["measured_energy"], free["delta_energy"], rel_tol=1e-10)
        assert math.isclose(projected["measured_energy"], free["free_energy"], rel_tol=1e-10)
        records.append(dict(
            job_id=item["job_id"], method=item["method"], stage="math", step=item["step"], lr=item["lr"],
            base_dtype=base_precision, target_dtype=precision, matrix=matrix, projection=matrix.split(".")[-2],
            rank_slots=len(sigmas), delta_energy=full["measured_energy"],
            full_variance=full["sigma_variance"], full_cv=full["sigma_cv"],
            full_p50_over_max=full["sigma_p50_over_max"], full_p90_over_max=full["sigma_p90_over_max"],
            prefix99_rank=prefix["prefix_rank"], prefix99_rank_fraction=prefix["prefix_rank"]/len(sigmas),
            prefix99_coverage=prefix["retained_energy_fraction"],
            prefix99_cv=prefix["cv"], exact99_cv=prefix["exact_99_cv"],
            exact99_last_sigma_scale=prefix["exact_99_last_sigma_scale"],
            free_slots=free["free_rank_slots"], free_energy=free["free_energy"],
            free_variance=projected["sigma_variance"], free_cv=projected["sigma_cv"],
        ))
    return records


def summarize(selected):
    first = selected[0]
    result = {key: first[key] for key in ("job_id", "method", "stage", "step", "lr", "base_dtype", "target_dtype")}
    energy = math.fsum(r["delta_energy"] for r in selected)
    result.update(matrix_count=len(selected), delta_frobenius=math.sqrt(energy),
                  free_energy_fraction_pooled=math.fsum(r["free_energy"] for r in selected)/energy)
    keys = ("full_variance", "full_cv", "full_p50_over_max", "full_p90_over_max", "prefix99_rank",
            "prefix99_rank_fraction", "prefix99_coverage", "prefix99_cv", "exact99_cv",
            "free_variance", "free_cv")
    for key in keys:
        values = [row[key] for row in selected]
        result[f"{key}_mean"] = mean(values)
        result[f"{key}_median"] = median(values)
    return result


def main():
    global BASE, MODELS

    manifest = json.loads((ROOT / "manifest.json").read_text())
    BASE = NumpySource(manifest["base"])
    names = {name for name in BASE.keys if name.endswith(("_proj.weight",)) and
             name.split(".")[-2] in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")}
    assert len(names) == 252
    MODELS = []
    for item in manifest["models"]:
        path = Path(item["path"])
        source = raw_projections(path) if item["kind"] == "actor" else NumpySource(path)
        if not names <= set(source.keys if isinstance(source, NumpySource) else source):
            raise ValueError(f"Missing projection matrices for job {item['job_id']}")
        MODELS.append((item, source))
        print("LOADED", item["job_id"], path, flush=True)

    records = []
    with mp.get_context("fork").Pool(min(40, len(os.sched_getaffinity(0)))) as workers:
        for i, rows in enumerate(workers.imap_unordered(analyze, sorted(names)), 1):
            records.extend(rows)
            if i % 36 == 0:
                print(f"MATH SPECTRA {i}/252", flush=True)
    order = {item["job_id"]: i for i, item in enumerate(manifest["models"])}
    records.sort(key=lambda row: (order[row["job_id"]], row["matrix"]))
    by_model = [[row for row in records if row["job_id"] == item["job_id"]] for item in manifest["models"]]
    assert all(len(rows) == 252 and {row["matrix"] for row in rows} == names for rows in by_model)
    write_csv(ROOT / "per_matrix.csv", records)
    write_csv(ROOT / "summary.csv", [summarize(rows) for rows in by_model])
    print("COMPLETE FOUR MATH CHECKPOINTS", flush=True)


if __name__ == "__main__":
    main()
