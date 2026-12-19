"""Compare Math50 update spectra on the shortest prefix that reaches 99% energy."""

import csv
import json
import math
import multiprocessing as mp
import os
from statistics import mean, median

from measure_distribution import CROSS, ROOT, NumpySource, spectrum, statistics, write_csv


def prefix99(singular):
    import numpy as np

    descending = np.asarray(singular)[::-1]
    cumulative = np.cumsum(descending**2)
    total = cumulative[-1]
    target = .99 * total
    last = int(np.searchsorted(cumulative, target))
    retained = descending[:last+1]
    prefix = statistics(retained)
    prefix_before_last = cumulative[last-1] if last else 0.
    assert prefix_before_last < target <= cumulative[last]
    exact = retained.copy()
    exact[-1] = math.sqrt(target - prefix_before_last)
    clipped = statistics(exact)
    assert math.isclose(clipped["measured_energy"], target, rel_tol=1e-12)
    return dict(
        rank_slots=len(descending), prefix_rank=len(retained), update_energy=float(total),
        retained_energy_fraction=float(cumulative[last]/total),
        cv=prefix["sigma_cv"], mean_sigma=prefix["sigma_mean"], variance=prefix["sigma_variance"],
        exact_99_cv=clipped["sigma_cv"], exact_99_last_sigma_scale=float(exact[-1]/retained[-1]),
    )


def measure(matrix):
    base, _ = BASE.get(matrix)
    rows = []
    for method, model in MODELS.items():
        weights, dtype = model.get(matrix)
        assert dtype == "torch.float32" and weights.shape == base.shape
        stats = prefix99(spectrum(weights - base))
        rows.append(dict(method=method, checkpoint=CHECKPOINTS[method], matrix=matrix,
                         projection=matrix.split(".")[-2], **stats))
    return rows


def summarize(rows):
    summaries = []
    for method in CHECKPOINTS:
        method_rows = [row for row in rows if row["method"] == method]
        assert len(method_rows) == 252
        for group in ("all", "11", "26"):
            selected = (method_rows if group == "all" else
                        [row for row in method_rows if (row["rank_slots"]+99)//100 == int(group)])
            summary = dict(method=method, checkpoint=CHECKPOINTS[method], sst_free_capacity_group=group,
                           matrix_count=len(selected))
            for key in ("prefix_rank", "retained_energy_fraction", "cv", "exact_99_cv"):
                values = [row[key] for row in selected]
                summary.update({f"{key}_mean": mean(values), f"{key}_median": median(values),
                                f"{key}_min": min(values), f"{key}_max": max(values)})
            summaries.append(summary)
    return summaries


CHECKPOINTS = {"grpo": 668499, "sdpo": 669355, "sst": 674031}


def main():
    global BASE, MODELS

    BASE = NumpySource(json.loads((CROSS / "inputs.json").read_text())["base"])
    with (CROSS / "math50_fp32_geometry.csv").open() as stream:
        MODELS = {row["math_method"]: NumpySource(row["model_path"]) for row in csv.DictReader(stream)}
    names = MODELS["grpo"].keys
    assert len(names) == 252 and names <= BASE.keys and all(model.keys == names for model in MODELS.values())
    rows = []
    with mp.get_context("fork").Pool(min(32, len(os.sched_getaffinity(0)))) as pool:
        for i, result in enumerate(pool.imap_unordered(measure, sorted(names)), 1):
            rows.extend(result)
            if i % 36 == 0:
                print(f"PREFIX SPECTRA {i}/252", flush=True)
    rows.sort(key=lambda row: (list(CHECKPOINTS).index(row["method"]), row["matrix"]))
    write_csv(ROOT / "prefix99_per_matrix.csv", rows)
    write_csv(ROOT / "prefix99_summary.csv", summarize(rows))
    print("PREFIX SPECTRA COMPLETE", flush=True)


if __name__ == "__main__":
    main()
