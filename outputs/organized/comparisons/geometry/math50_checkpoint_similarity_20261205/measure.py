"""Compare the signed leading components of three Math50 updates."""
import csv
from itertools import combinations
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
sys.path.insert(0, str(OUT.parent / "science10" / "science10_direction_similarity_20261202"))
from measure_parallel import NumpySource, RANKS, SUFFIXES, compare, dominant

BASE = OUT.parent.parent / "model/Qwen3-4B-Instruct-2507"
PATHS = {
    "668499": OUT / "r_free_compare_20261128/668499/fp32_projections",
    "668980-50": OUT / "two_sdpo_experiments/study-20261116-m10s10-m50s50/m50-s50/hf_models/01-math",
    "669355-50": OUT / "r_free_compare_20261128/669355-50/fp32_projections",
}
PAIRS = tuple(combinations(PATHS, 2))


def measure(name):
    base, _ = sources["base"].get(name)
    deltas = {}
    for job in PATHS:
        weights, dtype = sources[job].get(name)
        if dtype != "torch.float32" or weights.shape != base.shape:
            raise ValueError(f"Expected matching FP32 checkpoint weights for {job}, {name}")
        deltas[job] = weights - base
    bases = {job: dominant(delta) for job, delta in deltas.items()}
    return [
        dict(matrix=name, left=a, right=b, **compare(deltas[a], deltas[b], bases[a], bases[b]))
        for a, b in PAIRS
    ]


def summarize(rows, a, b):
    def total(field):
        return math.fsum(row[field] for row in rows)

    def average(field):
        return mean(row[field] for row in rows)

    aa, bb, ab = map(total, ("src_energy", "ref_energy", "inner"))
    result = dict(left=a, right=b, matrix_count=len(rows), left_norm=math.sqrt(aa),
                  right_norm=math.sqrt(bb), full_cosine_pooled=ab / math.sqrt(aa * bb),
                  full_cosine_mean=average("cosine"))
    for k in RANKS:
        sa, sb, cross = (total(f"{field}_{k}") for field in ("src_top_energy", "ref_top_energy", "top_inner"))
        result.update({
            f"top{k}_cosine_mean": average(f"top_cosine_{k}"),
            f"top{k}_cosine_median": median(row[f"top_cosine_{k}"] for row in rows),
            f"top{k}_cosine_pooled": cross / math.sqrt(sa * sb),
            f"top{k}_left_overlap": average(f"left_overlap_{k}"),
            f"top{k}_right_overlap": average(f"right_overlap_{k}"),
            f"top{k}_left_energy_fraction": sa / aa,
            f"top{k}_right_energy_fraction": sb / bb,
        })
    if (a, b) == ("668980-50", "669355-50"):
        result["norm_match_scale_of_right"] = math.sqrt(aa / bb)
        result["least_squares_scale_of_right"] = ab / bb
        result["right_times_10_norm"] = 10 * math.sqrt(bb)
        result["right_times_10_residual_relative_to_left"] = math.sqrt((aa + 100 * bb - 20 * ab) / aa)
        result["norm_matched_residual_relative_to_left"] = math.sqrt(2 - 2 * result["full_cosine_pooled"])
    return result


def write_table(filename, rows):
    path = ROOT / filename
    temporary = path.with_suffix(".tmp")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    global sources
    paths = {"base": BASE, **PATHS}
    sources = {name: NumpySource(path) for name, path in paths.items()}
    sets = [{name for name in source.keys if name.endswith(SUFFIXES)} for source in sources.values()]
    if len(sets[0]) != 252 or any(names != sets[0] for names in sets):
        raise ValueError("Expected the same 252 projection matrices in all checkpoints")
    for source in sources.values():
        for filename in set(source.weight_map[name] for name in sets[0]):
            source.header(filename)
    (ROOT / "inputs.json").write_text(json.dumps(dict(
        paths={name: str(path) for name, path in paths.items()}, ranks=RANKS,
        reference="Qwen3-4B-Instruct-2507", matrix_count=252, checkpoint_dtype="FP32",
        input_subtraction_dtype="FP64", solver="FP64 smaller Gram eigensolver",
    ), indent=2) + "\n")
    workers = min(40, len(os.sched_getaffinity(0)))
    rows = []
    print(f"Validated checkpoints; analysing 252 matrices with {workers} workers.", flush=True)
    names = sorted(sets[0], key=lambda name: (int(name.split(".")[2]), name))
    with mp.get_context("fork").Pool(workers) as pool:
        for i, batch in enumerate(pool.imap_unordered(measure, names), 1):
            rows.extend(batch)
            if i % 12 == 0:
                print(f"Completed {i}/252 matrices.", flush=True)
    rows.sort(key=lambda row: (row["left"], row["right"], int(row["matrix"].split(".")[2]), row["matrix"]))
    write_table("per_matrix.csv", rows)
    summary = []
    for a, b in PAIRS:
        selection = [row for row in rows if (row["left"], row["right"]) == (a, b)]
        if len(selection) != 252 or len({row["matrix"] for row in selection}) != 252:
            raise ValueError(f"Incomplete comparison for {a}, {b}")
        summary.append(summarize(selection, a, b))
    write_table("summary.csv", summary)
    print("MATH50 ANALYSIS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
