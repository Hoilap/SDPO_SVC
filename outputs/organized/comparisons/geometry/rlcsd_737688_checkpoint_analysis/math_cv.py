"""Summarize Math50 spectra and measure the CV in the fixed base tail."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys


ROOT = Path(__file__).resolve().parent
PARTS = 18
METRICS = (
    "effective_rank_energy", "directions_90", "directions_95", "directions_99",
    "prefix_cv_99", "full_cv", "fixed_tail_cv",
)
for directory in ("math50_singular_value_distribution_20261202", "math_cv_overview_20261202",
                  "r_free_compare_20261128"):
    sys.path.insert(0, str(ROOT.parent / directory))

from measure_distribution import NumpySource, statistics, write_csv
from measure_energy_ranks import measure_ranks
from prefix99 import prefix99


def read_analysis():
    previous = json.loads((ROOT / "summary.json").read_text())
    inputs = previous["inputs"]
    names = inputs["matrix_names"]
    if inputs["training_job"] != 737688 or inputs["steps"]["math50"] != 50 or len(set(names)) != 252:
        raise ValueError("Unexpected Math checkpoint analysis provenance")
    return previous, names


def archived_spectrum(names):
    records = {}
    for path in sorted((ROOT / "parts").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["matrix"] in records:
                raise ValueError(f"Duplicate saved spectrum: {row['matrix']}")
            records[row["matrix"]] = row["math"]["spectrum"]
    if set(records) != set(names):
        raise ValueError("Saved Math spectra do not cover the requested matrices")
    return records


def measure_part(part):
    from free_metrics import measure
    from measure_base_tail_energy import prepare

    previous, names = read_analysis()
    inputs = previous["inputs"]
    records = archived_spectrum(names)
    sources = {}
    for label in ("base", "math50"):
        path = Path(inputs["checkpoints"][label])
        index_hash = hashlib.sha256((path / "model.safetensors.index.json").read_bytes()).hexdigest()
        if index_hash != inputs["index_sha256"][label]:
            raise ValueError(f"Checkpoint index changed: {path}")
        sources[label] = NumpySource(path)

    rows = []
    print(f"Part {part} is measuring {len(names[part::PARTS])} matrices.", flush=True)
    for name in names[part::PARTS]:
        saved = records[name]
        singular = saved["singular_values"]
        if len(singular) != min(saved["shape"]) or not all(a >= b >= 0 for a, b in zip(singular, singular[1:])):
            raise ValueError(f"Invalid saved spectrum: {name}")
        ranks = measure_ranks(name, singular)
        prefix = prefix99(singular[::-1])
        full = statistics(singular)
        base, base_dtype = sources["base"].get(name)
        trained, trained_dtype = sources["math50"].get(name)
        if list(base.shape) != saved["shape"] or trained.shape != base.shape or trained_dtype != "torch.float32":
            raise ValueError(f"Unexpected checkpoint tensor: {name}")
        tail = measure(trained - base, prepare(base, 0.99))
        tail_stats = statistics(tail["free_singular_values"])
        if (ranks["rank99"] != prefix["prefix_rank"] or tail_stats["slots"] != (len(singular) + 99) // 100
                or not math.isclose(full["measured_energy"], tail["delta_energy"], rel_tol=2e-5)
                or not math.isclose(tail_stats["measured_energy"], tail["free_energy"], rel_tol=1e-12)):
            raise ValueError(f"Spectrum and projected energy verification failed: {name}")
        rows.append(dict(matrix=name, base_dtype=base_dtype, target_dtype=trained_dtype,
                         rank_slots=len(singular), fixed_tail_slots=tail_stats["slots"],
                         update_energy=ranks["update_energy"], fixed_tail_energy=tail["free_energy"],
                         effective_rank_energy=ranks["effective_rank_energy"], directions_90=ranks["rank90"],
                         directions_95=ranks["rank95"], directions_99=ranks["rank99"],
                         prefix_cv_99=prefix["exact_99_cv"], full_cv=full["sigma_cv"],
                         fixed_tail_cv=tail_stats["sigma_cv"]))
        print(f"Measured {name}", flush=True)
    path = ROOT / "math_cv_parts" / f"{part}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(rows, allow_nan=False) + "\n")
    temporary.replace(path)


def finalize():
    previous, names = read_analysis()
    rows = []
    for part in range(PARTS):
        part_rows = json.loads((ROOT / "math_cv_parts" / f"{part}.json").read_text())
        if [row["matrix"] for row in part_rows] != names[part::PARTS]:
            raise ValueError(f"Incomplete or duplicate matrix results in part {part}")
        rows.extend(part_rows)
    if not math.isclose(math.fsum(row["update_energy"] for row in rows),
                        previous["math_drift"]["delta_frobenius_norm"] ** 2, rel_tol=1e-12):
        raise ValueError("Saved matrix update energies disagree with previous drift results")
    summary = dict(job_id=737688, stage="math", step=50, matrix_count=len(rows),
                   **{metric: mean(row[metric] for row in rows) for metric in METRICS},
                   prefix_and_full_source="FP32 HF checkpoint; archived FP32 delta SVD")
    write_csv(ROOT / "math_cv_per_matrix.csv", sorted(rows, key=lambda row: row["matrix"]))
    write_csv(ROOT / "math_cv_summary.csv", [summary])
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=range(PARTS))
    args = parser.parse_args()
    if args.part is None:
        finalize()
    else:
        measure_part(args.part)
