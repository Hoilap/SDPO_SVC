"""Validate and consolidate the five Math checkpoint geometry summaries."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = (10, 20, 30, 40, 50)
SOURCE_ROOTS = (ROOT, ROOT / "retry_cpu4", ROOT / "parallel_cpu")
FIELDS = {
    "bottom50_frobenius_norm": "bottom50pct_norm",
    "E_bottom50": "bottom50pct_energy_fraction",
    "top1_frobenius_norm": "top1pct_norm",
    "E_top1": "top1pct_energy_fraction",
    "pooled_nss": "pooled_nss",
    "mean_matrix_nss": "mean_matrix_nss",
    "mean_max_principal_angle_deg": "mean_max_principal_angle_deg",
    "global_max_principal_angle_deg": "max_principal_angle_deg",
}

settings = None
rows = []
source_paths = {}
for step in STEPS:
    candidates = [root / f"step_{step}" for root in SOURCE_ROOTS]
    directory = next(path for path in candidates if (path / "summary.json").is_file())
    source_paths[str(step)] = str(directory.relative_to(ROOT))
    result = json.loads((directory / "summary.json").read_text())
    metadata = result["metadata"]
    metric = result["aggregate"]
    shared = {key: metadata[key] for key in ("job", "stage", "base", "cache", "rank", "matrix_names",
                                             "checkpoint_dtype", "geometry_method", "delta_method")}
    if settings is None:
        settings = shared
    if shared != settings or metadata["job"] != 668901 or metadata["step"] != step:
        raise ValueError(f"Unexpected checkpoint metadata at step {step}")
    with (directory / "geometry.csv").open(newline="") as stream:
        matrix_rows = list(csv.DictReader(stream))
    if [row["matrix"] for row in matrix_rows] != metadata["matrix_names"] or (
        len(matrix_rows) != metric["matrix_count"] or len(matrix_rows) != 252
    ):
        raise ValueError(f"Invalid projection coverage at step {step}")
    angles = [float(row["max_principal_angle_deg"]) for row in matrix_rows]
    if not all(0 <= angle <= 90 for angle in angles):
        raise ValueError(f"Invalid principal angle at step {step}")
    for key, expected in (
        ("mean_max_principal_angle_deg", math.fsum(angles) / len(angles)),
        ("max_principal_angle_deg", max(angles)),
        ("mean_matrix_nss", math.fsum(float(row["nss"]) for row in matrix_rows) / len(matrix_rows)),
        ("pooled_nss", math.sqrt(math.fsum(float(row["spectral_change_sq"]) for row in matrix_rows) /
                                 math.fsum(float(row["base_energy"]) for row in matrix_rows))),
    ):
        if not math.isclose(metric[key], expected, rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError(f"{key} does not match per-matrix records at step {step}")
    row = dict(step=step, **{name: metric[source] for name, source in FIELDS.items()})
    if not all(math.isfinite(value) for value in row.values()) or not (
        0 <= row["E_bottom50"] <= 1 and 0 <= row["E_top1"] <= 1
    ):
        raise ValueError(f"Invalid summary at step {step}")
    total_energy = metric["delta_frobenius_norm"] ** 2
    for label in ("bottom50", "top1"):
        norm = row[label + "_frobenius_norm"]
        if not math.isclose(norm ** 2, row["E_" + label] * total_energy, rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError(f"{label} norm and energy fraction disagree at step {step}")
    rows.append(row)

definitions = {
    "scope": "252 attention and MLP projection weights (q, k, v, o, gate, up, down)",
    "angles": "Each matrix's largest principal angle between the top-64 left singular spaces of base and checkpoint weights",
    "pooled_nss": "Square root of pooled squared shifts in the full singular spectra divided by pooled base spectral energy",
    "mean_matrix_nss": "Arithmetic mean of the 252 relative full singular-spectrum shifts",
    "E_bottom50": "Pooled energy fraction of each update matrix's smallest floor(min(m,n)/2) singular values",
    "E_top1": "Pooled energy fraction of each update matrix's largest ceil(min(m,n)/100) singular values",
    "bottom50_frobenius_norm": "Square root of pooled energy in those smallest singular values of delta W",
    "top1_frobenius_norm": "Square root of pooled energy in those largest singular values of delta W",
}
with (ROOT / "metrics.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
with (ROOT / "metrics_transposed.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["metric", *[f"step_{step}" for step in STEPS]])
    writer.writerows([metric, *[row[metric] for row in rows]] for metric in FIELDS)
(ROOT / "metrics.json").write_text(json.dumps(dict(metadata=settings, definitions=definitions,
                                                  source_paths=source_paths, rows=rows), indent=2) + "\n")
