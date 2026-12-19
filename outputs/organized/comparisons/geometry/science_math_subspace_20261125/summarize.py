"""Validate and pool checkpoint subspace results for comparison."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def summary(path):
    data = json.loads(path.read_text())
    fractions = data["energy_fraction"]
    result = {
        "job": path.name.split("-")[0],
        "matrices": data["matrix_count"],
        "delta_frobenius": math.sqrt(data["energy"]["total"]),
    }
    for p in (50, 90, 99):
        keys = [f"p{p}_{tag}" for tag in (
            "head_to_head", "head_to_tail", "tail_to_head", "tail_to_tail"
        )]
        if not math.isclose(sum(fractions[key] for key in keys), 1, abs_tol=1e-8):
            raise ValueError(f"{path}: incomplete partition at p{p}")
        result.update((f"{key}_pct", 100 * fractions[key]) for key in keys)
    for side in ("left", "right"):
        parts = [fractions[f"{side}_decile_{i}"] for i in range(1, 11)]
        thin = math.fsum(parts)
        null = fractions[f"{side}_null"]
        if not math.isclose(thin + null, 1, abs_tol=1e-8):
            raise ValueError(f"{path}: incomplete {side} partition")
        result[f"{side}_null_pct"] = 100 * null
        result[f"{side}_deciles_l1_from_uniform"] = math.fsum(abs(x / thin - 0.1) for x in parts)
        result.update((f"{side}_decile_{i}_pct", 100 * x) for i, x in enumerate(parts, 1))
    return result


if __name__ == "__main__":
    rows = [summary(path) for path in sorted(ROOT.glob("*-result.json"))]
    if not rows:
        raise SystemExit("No checkpoint results in analysis directory")
    with (ROOT / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
