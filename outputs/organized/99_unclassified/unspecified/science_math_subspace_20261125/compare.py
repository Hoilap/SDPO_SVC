"""Assemble the measured Math-to-Science spectrum and Math retention comparison."""

import csv
import json
import math
from pathlib import Path

from summarize import summary

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT.parent
SOURCES = {
    "673964": (OUTPUTS / "science_673964_geometry_20261121/math50_to_science50_metrics.csv", 100),
    "674031": (OUTPUTS / "science_674031_math_increment_20261125/metrics.csv", 1),
}
LABEL = {"673964": "SDPO", "674031": "SDPO+SST"}


def pooled_score(stage, sources):
    counts = stage["counts"]["questions_by_source"]
    return sum(stage["scores"][key] * counts[key] for key in sources) / sum(counts[key] for key in sources)


def results():
    evaluation = json.loads((ROOT / "evaluation.json").read_text())
    rows = []
    for job, (path, multiplier) in SOURCES.items():
        with path.open() as handle:
            raw = next(csv.DictReader(handle))
        top = float(raw["E_top1" if multiplier == 100 else "E_top1_pct"]) * multiplier
        bottom = float(raw["E_bottom50" if multiplier == 100 else "E_bottom50_pct"]) * multiplier
        norm = float(raw["top1_frobenius_norm"]) / math.sqrt(top / 100)
        row = dict(job=job, method=LABEL[job], science_lr=1e-5, delta_frobenius=norm,
                   delta_top1_energy_pct=top, delta_bottom50_energy_pct=bottom)
        manifest = json.loads((ROOT / f"{job}-input.json").read_text())
        for stage, expected in zip(("math50", "science50"), ("base", "target"), strict=True):
            data = evaluation[job][stage]
            if data["settings"]["actor_rollout_ref.model.path"] != manifest[expected]:
                raise ValueError(f"{job} {stage} evaluation checkpoint differs from spectrum checkpoint")
            if data["counts"]["responses_per_question"] != 8:
                raise ValueError(f"{job} {stage} evaluation rollout count differs")
            for key, val in data["scores"].items():
                row[f"{stage}_{key}"] = 100 * val
            row[f"{stage}_math_pooled"] = 100 * pooled_score(data, ("math", "math500"))
            if "gpqa" in data["scores"]:
                row[f"{stage}_science_pooled"] = 100 * pooled_score(data, ("sciknoweval", "gpqa"))
        for metric in ("math", "math500", "math_pooled"):
            row[f"{metric}_change_pp"] = row[f"science50_{metric}"] - row[f"math50_{metric}"]

        result_path = ROOT / f"{job}-result.json"
        if result_path.exists():
            measured = summary(result_path)
            if not math.isclose(measured["delta_frobenius"], norm, rel_tol=3e-5):
                raise ValueError(f"{job} norm disagrees between analyses")
            row.update({key: val for key, val in measured.items()
                        if key not in {"job", "delta_frobenius"}})
        rows.append(row)
    return rows


if __name__ == "__main__":
    rows = results()
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (ROOT / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
