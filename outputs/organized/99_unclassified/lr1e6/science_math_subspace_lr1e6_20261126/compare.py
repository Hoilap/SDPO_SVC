"""Join the measured update and Math-retention results for the 1e-6 pair."""

import csv
import json
import math
from pathlib import Path

from summarize import summary


ROOT = Path(__file__).resolve().parent
LABEL = {"669355": "SDPO", "668499": "GRPO"}
MATH = ("math", "math500")
SCIENCE = ("sciknoweval", "gpqa")


def pooled_score(stage, sources):
    counts = stage["counts"]["questions_by_source"]
    return sum(stage["scores"][key] * counts[key] for key in sources) / sum(counts[key] for key in sources)


def spectrum(job, result):
    if job == "669355":
        e = result["energy"]
        total = e["delta_spectrum_total"]
        top, bottom = e["delta_spectrum_top1"], e["delta_spectrum_bottom50"]
    else:
        old = json.loads((ROOT / "668499-input.json").read_text())
        total = old["total_delta_energy"]
        top = old["metrics"]["top1_frobenius_norm"] ** 2
        bottom = old["metrics"]["bottom50_frobenius_norm"] ** 2
        hashes = json.loads((ROOT.parent / "grpo_668499_science_increment_20261122/verified_shards.json").read_text())
        if result["shard_sha256"] != hashes:
            raise ValueError("GRPO checkpoint hashes differ from the archived spectrum analysis")
    if not math.isclose(total, result["energy"]["total"], rel_tol=5e-5):
        raise ValueError(f"{job}: update norm differs between analyses")
    return {
        "delta_frobenius": math.sqrt(result["energy"]["total"]),
        "delta_top1_frobenius": math.sqrt(top),
        "delta_bottom50_frobenius": math.sqrt(bottom),
        "delta_top1_energy_pct": 100 * top / total,
        "delta_bottom50_energy_pct": 100 * bottom / total,
    }


def results():
    evaluation = json.loads((ROOT / "evaluation.json").read_text())
    rows = []
    for job, label in LABEL.items():
        row = dict(job=job, method=label, science_lr=1e-6)
        manifest = json.loads((ROOT / f"{job}-input.json").read_text())
        for stage, expected in zip(("math50", "science50"), ("base", "target"), strict=True):
            data = evaluation[job][stage]
            if data["settings"]["actor_rollout_ref.model.path"] != manifest[expected]:
                raise ValueError(f"{job} {stage}: evaluation checkpoint differs from spectrum checkpoint")
            counts = data["counts"]
            if counts["responses_per_question"] != 8 or counts["num_samples"] != 8 * counts["num_questions"]:
                raise ValueError(f"{job} {stage}: incomplete eight-response evaluation")
            row.update((f"{stage}_{key}", 100 * val) for key, val in data["scores"].items())
            row[f"{stage}_math_pooled"] = 100 * pooled_score(data, MATH)
            if all(key in data["scores"] for key in SCIENCE):
                row[f"{stage}_science_pooled"] = 100 * pooled_score(data, SCIENCE)
        for key in (*MATH, "math_pooled"):
            row[f"{key}_change_pp"] = row[f"science50_{key}"] - row[f"math50_{key}"]
        result_path = ROOT / f"{job}-result.json"
        if result_path.exists():
            measured = summary(result_path)
            row.update({key: val for key, val in measured.items() if key != "job"})
            row.update(spectrum(job, json.loads(result_path.read_text())))
        rows.append(row)
    return rows


if __name__ == "__main__":
    rows = results()
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (ROOT / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
