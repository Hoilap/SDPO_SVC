"""Combine stage-local Code spectra and the matching LiveCodeBench evaluations."""

import csv
import json
import math
from pathlib import Path
from statistics import correlation, mean
import sys

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent / "effective_rank_plasticity_20261210"))
from analyze import average_ranks

METRICS = ("effective_rank_energy", "directions_90", "directions_95", "directions_99",
           "prefix_cv_99", "full_cv", "fixed_tail_cv")
SCORE_COLUMNS = ("score_mean8", "acc_mean8", "user_table")
MATH_JOBS = {668543: 668499, 673964: 668980, 669355: 669355, 589465: 579948, 674309: 674031,
             675167: 674056, 682257: 676907, 705318: 705318, 681989: 678254, 737688: 737688, 674650: 668980}


def read_csv(name):
    with (ROOT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def join_results():
    manifest = json.loads((ROOT / "inputs.json").read_text())
    evals = {row["job_id"]: row for row in read_csv("evaluation_scores.csv")}
    math_rows = {int(row["math_job"]): row for row in
                 read_csv("../effective_rank_plasticity_20261210/matched_results.csv")}
    joined = []
    matrix_names = None
    for run in manifest:
        job = str(run["job_id"])
        row, = read_csv(f"summary_{job}.csv")
        expected = (job, run["step"], run["lr"], run["base_dtype"], run["target_dtype"])
        recorded = (row["job_id"], int(row["step"]), float(row["lr"]), row["base_dtype"], row["target_dtype"])
        assert recorded == expected, job
        records = read_csv(f"per_matrix_{job}.csv")
        names = {record["matrix"] for record in records}
        assert len(records) == len(names) == int(row["matrix_count"]) == 252, job
        if matrix_names is None:
            matrix_names = names
        assert names == matrix_names
        for record in records:
            assert record["job_id"] == job
            assert record["base_dtype"] == row["base_dtype"] and record["target_dtype"] == row["target_dtype"]
            assert 0 < float(record["fixed_tail_energy"]) <= float(record["update_energy"])
            assert 0 < int(record["directions_90"]) <= int(record["directions_95"]) <= int(record["directions_99"])
        for field in METRICS:
            assert math.isclose(float(row[field]), mean(float(record[field]) for record in records), rel_tol=1e-14)
        for field in SCORE_COLUMNS:
            value = evals.get(job, {}).get(field)
            row[field] = float(value) if value else None
        math_run = math_rows[MATH_JOBS[run["job_id"]]]
        row["math_effective_rank_energy"] = float(math_run["effective_rank_energy"])
        if job != "674650" and math_run["plasticity"] and row["score_mean8"] is not None:
            row["four_stage_plasticity_with_score_mean8"] = (
                6 * float(math_run["plasticity"]) - float(math_run["livecodebench"]) + row["score_mean8"]
            ) / 6
        else:
            row["four_stage_plasticity_with_score_mean8"] = None
        row["evaluation_source"] = evals.get(job, {}).get("source", "")
        joined.append(row)
    return joined


def coefficients(paired, name, score, metric):
    x = [float(row[metric]) for row in paired]
    y = [row[score] for row in paired]
    return dict(subset=name, evaluation=score, metric=metric, n=len(paired),
                pearson=correlation(x, y), spearman=correlation(average_ranks(x), average_ranks(y)),
                jobs=" ".join(row["job_id"] for row in paired))


def study(rows):
    main = [row for row in rows if row["target_dtype"] == "torch.float32"
            and row["step"] == "20" and row["job_id"] != "674650"]
    include_other_seed = [row for row in rows if row["target_dtype"] == "torch.float32" and row["step"] == "20"]
    same_lr = [row for row in main if float(row["lr"]) == 1e-6]
    groups = {"FP32_Code20_one_per_lineage": main, "FP32_Code20_LR1e-6": same_lr,
              "FP32_Code20_both_SDPO_seeds": include_other_seed, "all_available": rows}
    for row in main:
        if row["score_mean8"] is not None:
            groups[f"FP32_Code20_leave_out_{row['job_id']}"] = [other for other in main if other is not row]
    results = []
    for name, group in groups.items():
        for score in SCORE_COLUMNS:
            paired = [row for row in group if row[score] is not None]
            if len(paired) < 3:
                continue
            for metric in (*METRICS, "math_effective_rank_energy"):
                results.append(coefficients(paired, name, score, metric))
        score = "four_stage_plasticity_with_score_mean8"
        paired = [row for row in group if row[score] is not None]
        if len(paired) >= 3:
            results.append(coefficients(paired, name, score, "math_effective_rank_energy"))
    return results


if __name__ == "__main__":
    results = join_results()
    write_csv("summary.csv", results)
    write_csv("correlations.csv", study(results))
