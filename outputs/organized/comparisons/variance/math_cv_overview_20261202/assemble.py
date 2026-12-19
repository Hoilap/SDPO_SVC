"""Combine the FP32 spectra discussed in the conversation into number lines."""

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent


def csv_rows(relative):
    with (OUT / relative).open() as stream:
        return list(csv.DictReader(stream))


def collect_energy_ranks(paired):
    core_jobs = {"grpo": 668499, "sdpo": 669355, "sst": 674031}
    measured = defaultdict(dict)
    for row in csv_rows("math50_direction_dispersion_20261202/per_matrix.csv"):
        measured[core_jobs[row["method"]]][row["matrix"]] = tuple(
            int(row[f"energy_rank_{percent}pct"]) for percent in (90, 95, 99)
        )

    reference = defaultdict(dict)
    for row in csv_rows("math50_singular_value_distribution_20261202/prefix99_per_matrix.csv"):
        reference[int(row["checkpoint"])][row["matrix"]] = int(row["prefix_rank"])
    for folder in ("math_prefix99_controls_20261202", "math_cv_668478_20261202"):
        for row in csv_rows(f"{folder}/per_matrix.csv"):
            reference[int(row["job_id"])][row["matrix"]] = int(row["prefix99_rank"])
    for job, report in paired.items():
        reference[int(job)] = {row["matrix"]: row["rank99"] for row in report["rows"]}

    for job, known in reference.items():
        if job not in measured:
            measured[job] = {
                row["matrix"]: tuple(int(row[f"rank{percent}"]) for percent in (90, 95, 99))
                for row in csv_rows(f"{ROOT.name}/energy_ranks_{job}.csv")
            }
        ranks = measured[job]
        assert ranks.keys() == known.keys() and len(ranks) == 252, job
        for matrix, (r90, r95, r99) in ranks.items():
            assert 0 < r90 <= r95 <= r99 == known[matrix], (job, matrix, r90, r95, r99, known[matrix])
    return {job: tuple(mean(column) for column in zip(*ranks.values())) for job, ranks in measured.items()}


def update_summary():
    core = "math50_singular_value_distribution_20261202"
    controls = "math_prefix99_controls_20261202"
    suite = csv_rows(f"{core}/summary.csv")
    by_scope = {(r["scope"], r["method"]): r["sigma_cv_mean"] for r in suite}
    core_labels = {
        668499: ("GRPO", 1e-6), 669355: ("普通 SDPO", 1e-6), 674031: ("SDPO+SST", 1e-5),
    }
    companion_labels = {
        674056: "SDPO 梯度缩放 γ=1.1", 678254: "SDPO Seqreward", 675297: "SDPO Seqreward",
        668901: "普通 SDPO", 668478: "SDPO 绝对优势加权",
        668980: "普通 SDPO", 673997: "SDPO 梯度缩放 γ=1.1",
    }
    paired_path = f"{controls}/paired_dense_prefix99.json"
    paired = json.loads((OUT / paired_path).read_text())
    energy_ranks = collect_energy_ranks(paired)
    rows = []

    def add(job, label, step, lr, rank, prefix_cv, full_cv, free_cv, prefix_source, free_source):
        r90, r95, r99 = energy_ranks[job]
        assert math.isclose(r99, float(rank), rel_tol=1e-12), job
        rows.append(dict(job_id=job, method=label, math_steps=step, math_lr=lr,
                         directions_90=r90, directions_95=r95, directions_99=float(rank),
                         prefix_cv_99=float(prefix_cv), full_cv=float(full_cv),
                         fixed_tail_cv=float(free_cv), prefix_and_full_source=prefix_source,
                         fixed_tail_source=free_source))

    for r in csv_rows(f"{core}/prefix99_summary.csv"):
        if r["sst_free_capacity_group"] != "all":
            continue
        job, method = int(r["checkpoint"]), r["method"]
        assert int(r["matrix_count"]) == 252
        label, lr = core_labels[job]
        add(job, label, 50, lr, r["prefix_rank_mean"], r["exact_99_cv_mean"],
            by_scope["full", method], by_scope["fixed_base_free_block", method],
            f"{core}/prefix99_summary.csv + {core}/summary.csv", f"{core}/summary.csv")

    for path in (f"{controls}/summary.csv", "math_cv_668478_20261202/summary.csv"):
        for r in csv_rows(path):
            assert r["target_dtype"] == "torch.float32" and int(r["matrix_count"]) == 252 and r["stage"] == "math"
            job = int(r["job_id"])
            add(job, companion_labels[job], int(r["step"]), float(r["lr"]),
                r["prefix99_rank_mean"], r["exact99_cv_mean"], r["full_cv_mean"], r["free_cv_mean"], path, path)

    extra_path = "r_free_extra_20261128/results.json"
    extra_rows = [row for row in json.loads((OUT / extra_path).read_text())["matrices"]
                  if row["checkpoint"] == "668980-50" and row["precision"] == "FP32"]
    new_tail = f"{ROOT.name}/673997_free_per_matrix.csv"
    new_rows = csv_rows(new_tail)
    spectrum_rows = {668980: extra_rows, 673997: new_rows}
    free_668980 = [row["metrics"]["free_singular_values"] for row in extra_rows]

    def cv(values):
        center = mean(values)
        return math.sqrt(mean((value - center)**2 for value in values))/center

    for job, tail_cv, source in (
        (668980, mean(cv(values) for values in free_668980), extra_path),
        (673997, mean(float(row["free_cv"]) for row in new_rows), new_tail),
    ):
        r = paired[str(job)]
        names = {row["matrix"] for row in spectrum_rows[job]}
        assert len(names) == r["matrix_count"] == 252 and names == {row["matrix"] for row in r["rows"]}
        add(job, companion_labels[job], 50, 1e-5, r["r99_mean"], r["exact99_cv_mean"], r["full_cv_mean"],
            tail_cv, paired_path, source)

    assert len(rows) == len({r["job_id"] for r in rows}) == 10
    rows.sort(key=lambda row: row["prefix_cv_99"])
    with (ROOT / "summary.csv").open("w", newline="") as stream:
        csv_writer = csv.DictWriter(stream, list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    html_path = ROOT / "math-update-number-lines.html"
    original = html_path.read_text()
    array = json.dumps(rows, ensure_ascii=False, indent=2)
    html, changed = re.subn(
        r'(<script type="application/json" id="math-cv-overview-data">)\s*.*?\s*(</script>)',
        lambda match: match[1] + "\n" + array + "\n  " + match[2], original, flags=re.S
    )
    assert changed == 1
    html_path.write_text(html)
    for row in rows:
        print(row["job_id"], *[f"{row[key]:.6g}" for key in
                               ("directions_90", "directions_95", "directions_99", "prefix_cv_99",
                                "full_cv", "fixed_tail_cv")])


if __name__ == "__main__":
    update_summary()
