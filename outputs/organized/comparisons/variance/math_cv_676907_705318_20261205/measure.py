"""Compute the Math update spectrum metrics used in the December 2 comparison."""

import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
for directory in (
    "math50_singular_value_distribution_20261202",
    "math_cv_overview_20261202",
    "r_free_compare_20261128",
):
    sys.path.insert(0, str(ROOT.parent / directory))

from free_metrics import measure as measure_free
from measure_base_tail_energy import prepare
from measure_distribution import NumpySource, spectrum, statistics, write_csv
from measure_energy_ranks import measure_ranks
from prefix99 import prefix99

SUFFIXES = tuple(f".{key}_proj.weight" for key in ("q", "k", "v", "o", "gate", "up", "down"))
METRICS = (
    "effective_rank_energy", "directions_90", "directions_95", "directions_99",
    "prefix_cv_99", "full_cv", "fixed_tail_cv",
)


def analyze(matrix):
    base, base_dtype = BASE.get(matrix)
    basis = prepare(base, 0.99)
    rows = []
    for model, source, kind in MODELS:
        trained, target_dtype = (source.get(matrix) if kind == "hf" else
                                 (source[matrix], "torch.float32"))
        if trained.shape != base.shape or target_dtype != "torch.float32":
            raise ValueError(f"Expected matching FP32 projection for {model['job_id']}/{matrix}")
        delta = trained - base
        del trained
        singular = spectrum(delta)
        ranks = measure_ranks(matrix, singular[::-1])
        prefix = prefix99(singular)
        full = statistics(singular)
        free = measure_free(delta, basis)
        tail = statistics(free["free_singular_values"])
        assert ranks["rank99"] == prefix["prefix_rank"], matrix
        assert free["free_rank_slots"] == (len(singular) + 99) // 100, matrix
        assert math.isclose(full["measured_energy"], free["delta_energy"], rel_tol=1e-10), matrix
        assert math.isclose(tail["measured_energy"], free["free_energy"], rel_tol=1e-10), matrix
        rows.append(dict(
            job_id=model["job_id"], matrix=matrix, base_dtype=base_dtype, target_dtype=target_dtype,
            rank_slots=len(singular), fixed_tail_slots=free["free_rank_slots"],
            update_energy=ranks["update_energy"], fixed_tail_energy=free["free_energy"],
            effective_rank_energy=ranks["effective_rank_energy"], directions_90=ranks["rank90"],
            directions_95=ranks["rank95"], directions_99=ranks["rank99"],
            prefix_cv_99=prefix["exact_99_cv"], full_cv=full["sigma_cv"], fixed_tail_cv=tail["sigma_cv"],
        ))
    return rows


def main():
    global BASE, MODELS
    inputs = json.loads((ROOT / "inputs.json").read_text())
    BASE = NumpySource(inputs["base"])
    names = {name for name in BASE.keys if name.endswith(SUFFIXES)}
    assert len(names) == 252
    MODELS = []
    for model in inputs["models"]:
        kind = model["kind"]
        if kind == "hf":
            source = NumpySource(model["path"])
            projections = {name for name in source.keys if name.endswith(SUFFIXES)}
            dtypes = {source.header(source.weight_map[name])[0][name]["dtype"] for name in projections}
            assert dtypes == {"F32"}, (model["path"], dtypes)
        elif kind == "actor":
            from spectra import raw_projections

            source = raw_projections(Path(model["path"]))
            projections = set(source)
        else:
            raise ValueError(f"Unknown checkpoint kind {kind}")
        assert names == projections, (model["path"], names ^ projections)
        MODELS.append((model, source, kind))
        print(f"Verified FP32 model {model['job_id']}: {model['path']}", flush=True)

    workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")), len(os.sched_getaffinity(0)))
    records = []
    with mp.get_context("fork").Pool(workers) as pool:
        for count, rows in enumerate(pool.imap_unordered(analyze, sorted(names)), 1):
            records.extend(rows)
            if count % 12 == 0:
                print(f"Measured {count}/{len(names)} matrix names", flush=True)
    records.sort(key=lambda row: (row["job_id"], row["matrix"]))
    summaries = []
    for model, _, _ in MODELS:
        rows = [row for row in records if row["job_id"] == model["job_id"]]
        assert len(rows) == len(names) and {row["matrix"] for row in rows} == names
        summaries.append(dict(
            job_id=model["job_id"], stage="math", step=model["step"], matrix_count=len(rows),
            **{metric: mean(row[metric] for row in rows) for metric in METRICS},
            prefix_and_full_source=f"FP32 {model['kind']} checkpoint; per_matrix.csv",
        ))
    write_csv(ROOT / "per_matrix.csv", records)
    write_csv(ROOT / "summary.csv", summaries)
    print("Completed and verified all metrics", flush=True)


if __name__ == "__main__":
    main()
