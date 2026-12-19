"""Validate shard results and collect projection, layer, and aggregate geometry."""

import csv
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parent
COMPARISONS = ("base_to_math", "base_to_science", "math_to_science")
ANGLE = "max_principal_angle_deg"


def summarize(rows, comparison):
    values = [r[comparison] for r in rows]
    ordered = sorted(v[ANGLE] for v in values)
    position = (len(ordered) - 1) * 0.95
    index = int(position)
    p95 = ordered[index] + (position - index) * (ordered[min(index + 1, len(ordered) - 1)] - ordered[index])
    largest = max(rows, key=lambda row: row[comparison][ANGLE])
    return dict(
        comparison=comparison,
        matrices=len(rows),
        pooled_nss=math.sqrt(
            math.fsum(v["spectral_change_sq"] for v in values) / math.fsum(v["base_energy"] for v in values)
        ),
        mean_matrix_nss=statistics.fmean(v["nss"] for v in values),
        mean_max_angle_deg=statistics.fmean(ordered),
        median_max_angle_deg=statistics.median(ordered),
        p95_max_angle_deg=p95,
        global_max_angle_deg=largest[comparison][ANGLE],
        largest_angle_matrix=largest["matrix"],
    )


def write_csv(filename, rows):
    with (ROOT / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    plan = json.loads((ROOT / "manifest.json").read_text())
    assert json.loads((ROOT / "base_cache_verified.json").read_text()) == plan["cache_shard_sha256"]
    records = []
    for part in range(plan["parts"]):
        rows = [json.loads(line) for line in (ROOT / f"part_{part:02d}.jsonl").read_text().splitlines()]
        assert [row["matrix"] for row in rows] == plan["matrices"][part::plan["parts"]], part
        records.extend(rows)
    assert len(records) == len({row["matrix"] for row in records}) == 252
    for row in records:
        assert row["base_to_math"]["base_energy"] == row["base_to_science"]["base_energy"]
        for comparison in COMPARISONS:
            values = row[comparison]
            assert 0 <= values[ANGLE] <= 90 and values["base_energy"] > 0
            assert math.isclose(values["nss"] ** 2, values["spectral_change_sq"] / values["base_energy"], rel_tol=1e-12)
    records.sort(key=lambda row: row["matrix"])
    summary = [summarize(records, label) for label in COMPARISONS]

    # An independent earlier run of the same Math checkpoint establishes a numerical reference.
    prior = summary[0]
    assert math.isclose(prior["pooled_nss"], 2.927703214850385e-05, rel_tol=1e-6)
    assert math.isclose(prior["mean_max_angle_deg"], 1.01092176046239, rel_tol=1e-6)
    assert math.isclose(prior["global_max_angle_deg"], 18.915358756913083, rel_tol=1e-6)
    projections, layers = {}, {}
    for row in records:
        layer = int(row["matrix"].split(".")[2])
        projection = row["matrix"].split(".")[-2]
        projections.setdefault(projection, []).append(row)
        layers.setdefault(layer, []).append(row)
    assert sorted(layers) == list(range(36)) and set(map(len, layers.values())) == {7}
    assert len(projections) == 7 and set(map(len, projections.values())) == {36}
    write_csv("metrics.csv", summary)
    write_csv("metrics_by_projection.csv", [
        dict(projection=projection, **summarize(rows, label))
        for projection, rows in sorted(projections.items()) for label in COMPARISONS
    ])
    write_csv("metrics_by_layer.csv", [
        dict(layer=layer, **summarize(rows, label))
        for layer, rows in sorted(layers.items()) for label in COMPARISONS
    ])
    write_csv("metrics_by_matrix.csv", [
        dict(matrix=row["matrix"], comparison=label, **row[label])
        for row in records for label in COMPARISONS
    ])
    (ROOT / "metrics.json").write_text(json.dumps({"metadata": plan, "comparisons": summary}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("Verified 252 matrices, base shard hashes, and the independently measured Math baseline")


if __name__ == "__main__":
    main()
