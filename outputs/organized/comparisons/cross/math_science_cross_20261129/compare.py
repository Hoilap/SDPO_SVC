"""Summarize the matched Science50 arms from verified evaluation and geometry."""

import csv

from launch import ARMS, COUNTS, ROOT, read


def evaluation(path):
    metrics = read(path)
    assert metrics["questions_by_source"] == COUNTS and metrics["num_samples"] == 8 * sum(COUNTS.values())
    values = {}
    for name in COUNTS:
        (value,) = [value for key, value in metrics["metrics"].items() if f"/{name}/score/mean@8" in key]
        values[name] = 100 * value
    for name, sources in (("math", ("aime24", "aime25", "math500")),
                          ("science", ("sciknoweval", "gpqa"))):
        values[name] = sum(values[s] * COUNTS[s] for s in sources) / sum(COUNTS[s] for s in sources)
    return values


def write_table(name, rows):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    baselines = {name: evaluation(ROOT / f"{name}-sdpo/math50/math50/0.metrics.json")
                 for name in ("grpo", "sst")}
    rows = []
    for arm, (start, method) in ARMS.items():
        dest = ROOT / arm
        completed = read(dest / "complete.json")
        before = baselines[start]
        after = evaluation(dest / "science50/science50/0.metrics.json")
        geometry = read(dest / "spectra_summary.json")
        (equal,) = [probe for probe in geometry["science_equal_norm"] if probe["relative_norm"] == .001]
        rows.append(dict(arm=arm, job_id=completed["job_id"], math_method=start, science_method=method,
                         **{f"after_{key}": after[key] for key in after},
                         **{f"change_{key}_pp": after[key] - before[key] for key in after},
                         **{f"math_{key}": value for key, value in geometry["math_stage"].items()},
                         **{f"science_{key}": value for key, value in geometry["science_stage"].items()},
                         **{f"science_match_{key}": value for key, value in equal.items()},
                         **geometry["science_in_math_delta_head"]))
    write_table("crossover_results.csv", rows)
    write_table("math50_baselines.csv", [dict(method=key, **value) for key, value in baselines.items()])
    contrasts = (
        ("Math starting checkpoint at fixed Science SDPO", "sst-sdpo", "grpo-sdpo"),
        ("Science SST on GRPO Math", "grpo-sst", "grpo-sdpo"),
        ("Science GRPO on SST Math", "sst-grpo", "sst-sdpo"),
    )
    columns = ("change_math_pp", "change_science_pp", "science_delta_frobenius",
               "science_match_mean_D64", "science_match_mean_A64",
               "focused_overlap_over_isotropic")
    by_arm = {row["arm"]: row for row in rows}
    write_table("crossover_contrasts.csv", [
        dict(contrast=name, arm=arm, reference=reference,
             **{key: by_arm[arm][key] - by_arm[reference][key] for key in columns})
        for name, arm, reference in contrasts
    ])


if __name__ == "__main__":
    main()
