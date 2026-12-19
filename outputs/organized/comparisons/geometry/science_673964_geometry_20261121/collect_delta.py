"""Join update spectrum sums with the verified Math-to-Science geometry."""

import csv
import json
import math

from collect import ROOT, write_csv
from compute import read


def main():
    manifest = read(ROOT / "manifest.json")
    geometry = read(ROOT / "metrics.json")
    assert geometry["metadata"] == manifest
    comparison, = (v for v in geometry["comparisons"] if v["comparison"] == "math_to_science")
    records = []
    for part in range(manifest["parts"]):
        data = (ROOT / f"delta_part_{part:02d}.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in data]
        assert [r["matrix"] for r in rows] == manifest["matrices"][part::manifest["parts"]], part
        records.extend(rows)

    assert len(records) == len({r["matrix"] for r in records}) == comparison["matrices"] == 252
    for row in records:
        rank = row["rank"]
        assert rank == min(row["shape"])
        assert row["bottom_count"] == rank // 2 and row["top_count"] == math.ceil(rank / 100)
        assert math.isclose(row["delta_energy"], row["direct_energy"], rel_tol=2e-5)
        assert 0 <= row["bottom_energy"] + row["top_energy"] <= row["delta_energy"]

    total = math.fsum(row["delta_energy"] for row in records)
    bottom = math.fsum(row["bottom_energy"] for row in records)
    top = math.fsum(row["top_energy"] for row in records)
    summary = dict(
        bottom50_frobenius_norm=math.sqrt(bottom),
        E_bottom50=bottom / total,
        top1_frobenius_norm=math.sqrt(top),
        E_top1=top / total,
        pooled_nss=comparison["pooled_nss"],
        mean_matrix_nss=comparison["mean_matrix_nss"],
        mean_max_principal_angle_deg=comparison["mean_max_angle_deg"],
        global_max_principal_angle_deg=comparison["global_max_angle_deg"],
    )
    write_csv("math50_to_science50_metrics.csv", [summary])
    with (ROOT / "math50_to_science50_metrics_transposed.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "math50_to_science50"])
        writer.writerows(summary.items())
    print(json.dumps(summary, indent=2))
    print(f"Verified {len(records)} matrices; full update Frobenius norm = {math.sqrt(total):.12g}")


if __name__ == "__main__":
    main()
