"""Match Math update spectra to the reported diagonal evaluation scores."""

import csv
from itertools import groupby
import math
from pathlib import Path
from statistics import correlation, mean

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT.parent
BENCHMARKS = ("aime", "math500", "gpqa", "sciknoweval", "tool", "livecodebench")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rank_sources():
    ranks = {}

    def add(job, step, value, source, precision="FP32"):
        key = (int(job), int(step))
        assert key not in ranks and 0 < value <= 2560
        ranks[key] = dict(effective_rank_energy=value, checkpoint_precision=precision, rank_source=source)

    path = "math50_direction_dispersion_20261202/summary.csv"
    jobs = {"grpo": 668499, "sdpo": 669355, "sst": 674031}
    for row in read_csv(INPUTS / path):
        if row["projection"] == "all":
            assert int(row["matrix_count"]) == 252
            add(jobs[row["method"]], 50, float(row["entropy_rank_mean"]), path)

    path = "effective_rank_20261127/summary.csv"
    for row in read_csv(INPUTS / path):
        key = (int(row["job"]), int(row["step"]))
        if key in {(668901, 50), (668980, 50), (673997, 50), (674056, 10), (579948, 93)}:
            assert int(row["matrix_count"]) == 252
            add(*key, float(row["entropy_rank_energy_full_mean"]), path,
                "BF16" if key[0] == 579948 else "FP32")

    for job in (668478, 675297, 678254):
        path = f"math_cv_overview_20261202/effective_rank_{job}.csv"
        rows = read_csv(INPUTS / path)
        assert len(rows) == len({row["matrix"] for row in rows}) == 252
        add(job, 50, mean(float(row["effective_rank_energy"]) for row in rows), path)

    for path in ("math_cv_676907_705318_20261205/summary.csv", "rlcsd_737688_checkpoint_analysis/math_cv_summary.csv"):
        for row in read_csv(INPUTS / path):
            assert row["stage"] == "math" and int(row["matrix_count"]) == 252
            add(row["job_id"], row["step"], float(row["effective_rank_energy"]), path)
    return ranks


def matched_results():
    ranks = rank_sources()
    out = []
    for row in read_csv(ROOT / "diagonal_scores.csv"):
        job, step = int(row["math_job"]), int(row["math_steps"])
        scores = {key: float(row[key]) if row[key] else None for key in BENCHMARKS}
        math_score = mean(scores[key] for key in ("aime", "math500"))
        science_score = mean(scores[key] for key in ("gpqa", "sciknoweval"))
        tool_score, code_score = scores["tool"], scores["livecodebench"]
        plasticity = mean(scores.values()) if code_score is not None and tool_score is not None else None
        if plasticity is not None:
            assert math.isclose(float(row["reported_plasticity"]), plasticity, abs_tol=1e-10)
        out.append(dict(
            run=row["run"], math_job=job, math_steps=step, lr=float(row["lr"]), **ranks[job, step], **scores,
            math_diagonal=math_score, science_diagonal=science_score, plasticity=plasticity,
            domain_equal_plasticity=(mean((math_score, science_score, tool_score, code_score))
                                     if plasticity is not None else None),
        ))
    assert len(out) == len({row["math_job"] for row in out}) == 13
    return out


def average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(order)
    start = 1
    for _, group in groupby(order, key=values.__getitem__):
        indices = list(group)
        center = start + (len(indices) - 1) / 2
        for index in indices:
            ranks[index] = center
        start += len(indices)
    return ranks


def correlations(rows, name, outcome):
    paired = [(row["effective_rank_energy"], row[outcome]) for row in rows if row[outcome] is not None]
    ranks, values = zip(*paired, strict=True)
    return dict(subset=name, outcome=outcome, n=len(paired),
                pearson=correlation(ranks, values), spearman=correlation(average_ranks(ranks), average_ranks(values)),
                jobs=" ".join(str(row["math_job"]) for row in rows if row[outcome] is not None))


def analyze(rows):
    fp32 = [row for row in rows if row["checkpoint_precision"] == "FP32"]
    math50 = [row for row in fp32 if row["math_steps"] == 50]
    same_lr = [row for row in math50 if row["lr"] == 1e-6]
    math50_no_collapse = [row for row in math50 if row["math_job"] != 675297]
    subgroups = {
        "FP32_all_steps": fp32,
        "FP32_Math50": math50,
        "FP32_Math50_no_675297": math50_no_collapse,
        "FP32_Math50_LR1e-6": same_lr,
        "FP32_Math50_LR1e-6_no_668499": [row for row in same_lr if row["math_job"] != 668499],
        "FP32_Math50_no_674031": [row for row in math50 if row["math_job"] != 674031],
        "FP32_Math50_no_668980": [row for row in math50 if row["math_job"] != 668980],
        "FP32_Math50_no_668980_or_674031": [row for row in math50 if row["math_job"] not in (668980, 674031)],
        "mixed_precision_and_steps": rows,
    }
    outcomes = ("math_diagonal", "science_diagonal", "tool", "livecodebench", "plasticity", "domain_equal_plasticity",
                "aime", "math500", "gpqa", "sciknoweval")
    result = [correlations(group, subset, outcome) for subset, group in subgroups.items() for outcome in outcomes]
    paired = [row for row in math50 if row["plasticity"] is not None]
    result.append(correlations(paired, "FP32_Math50_complete_runs", "math_diagonal"))
    for excluded in paired:
        result.append(correlations([row for row in paired if row is not excluded],
                                   f"FP32_Math50_leave_out_{excluded['math_job']}", "plasticity"))
    return result


if __name__ == "__main__":
    rows = matched_results()
    write_csv("matched_results.csv", rows)
    write_csv("correlations.csv", analyze(rows))
