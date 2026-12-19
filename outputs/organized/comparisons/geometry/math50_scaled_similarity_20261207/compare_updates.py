"""Compare checkpoint updates using truncated cosines, subspaces, and mode matching."""
import csv
from itertools import combinations
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "math50_checkpoint_similarity_20261205"
sys.path.insert(0, str(ORIGINAL))
from measure import BASE, PATHS, NumpySource, RANKS, SUFFIXES, compare, dominant

SCALE = 6.57
SCALED = "669355-50×6.57"
MODELS = {**PATHS, SCALED: ORIGINAL / "669355-50-delta6p57x"}
PAIRS = tuple(combinations(MODELS, 2))
K = max(RANKS)


def energy(array):
    return float(np.einsum("ij,ij->", array, array))


def mode_diagnostics(delta_a, delta_b, basis_a, basis_b):
    u_a, v_a, _, _ = basis_a
    u_b, v_b, _, _ = basis_b
    alignment = np.abs((u_a.T @ u_b) * (v_a.T @ v_b))
    i, j = linear_sum_assignment(alignment, maximize=True)
    return dict(
        same_rank_unsigned_mode_mean=float(np.trace(alignment) / K),
        matched_unsigned_mode_mean=float(alignment[i, j].mean()),
        fraction_matched_to_different_rank=float(np.mean(i != j)),
        ref_energy_in_src_top64=energy(u_a.T @ delta_b @ v_a),
    )


def measure(name):
    base, _ = SOURCES["base"].get(name)
    deltas = {}
    for job in MODELS:
        weights, dtype = SOURCES[job].get(name)
        if dtype != "torch.float32" or weights.shape != base.shape:
            raise ValueError(f"Expected matching FP32 checkpoint weights for {job}, {name}")
        deltas[job] = weights - base
    bases = {job: dominant(delta) for job, delta in deltas.items()}
    ideal = SCALE * deltas["669355-50"]
    ideal_energy = energy(ideal)
    rounding_energy = energy(deltas[SCALED] - ideal)
    results = []
    for a, b in PAIRS:
        x, y = deltas[a], deltas[b]
        metrics = compare(x, y, bases[a], bases[b])
        modes = mode_diagnostics(x, y, bases[a], bases[b])
        results.append(dict(matrix=name, left=a, right=b, rows=x.shape[0], columns=x.shape[1],
                            **metrics, **modes))
    return results, (ideal_energy, rounding_energy)


def summarize(rows, a, b):
    def total(field):
        return math.fsum(row[field] for row in rows)

    def average(field):
        return mean(row[field] for row in rows)

    aa, bb, ab = map(total, ("src_energy", "ref_energy", "inner"))
    result = dict(
        left=a, right=b, matrix_count=len(rows), left_norm=math.sqrt(aa), right_norm=math.sqrt(bb),
        full_cosine_pooled=ab / math.sqrt(aa * bb), full_cosine_mean=average("cosine"),
        same_rank_unsigned_mode_mean=average("same_rank_unsigned_mode_mean"),
        matched_unsigned_mode_mean=average("matched_unsigned_mode_mean"),
        fraction_matched_to_different_rank=average("fraction_matched_to_different_rank"),
        left_energy_in_right_top64=total("captured_energy_64") / aa,
        right_energy_in_left_top64=total("ref_energy_in_src_top64") / bb,
        random_top64_left_overlap=mean(K / row["rows"] for row in rows),
        random_top64_right_overlap=mean(K / row["columns"] for row in rows),
        left_top64_boundary_gap_median=median(row["src_boundary_gap_64"] for row in rows),
        right_top64_boundary_gap_median=median(row["ref_boundary_gap_64"] for row in rows),
    )
    for k in RANKS:
        sa, sb, cross = (total(f"{field}_{k}") for field in ("src_top_energy", "ref_top_energy", "top_inner"))
        result.update({
            f"top{k}_cosine_mean": average(f"top_cosine_{k}"),
            f"top{k}_cosine_pooled": cross / math.sqrt(sa * sb),
            f"top{k}_left_overlap": average(f"left_overlap_{k}"),
            f"top{k}_right_overlap": average(f"right_overlap_{k}"),
        })
    return result


def write_table(name, rows):
    temporary = ROOT / f"{name}.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(ROOT / name)


def main():
    global SOURCES
    metadata = json.loads((MODELS[SCALED] / "extrapolation.json").read_text())
    if metadata["scale"] != SCALE or metadata["step"] != 50 or Path(metadata["base"]) != BASE:
        raise ValueError("Scaled checkpoint provenance does not match the requested Math50 extrapolation")
    paths = {"base": BASE, **MODELS}
    SOURCES = {name: NumpySource(path) for name, path in paths.items()}
    sets = [{name for name in source.keys if name.endswith(SUFFIXES)} for source in SOURCES.values()]
    if len(sets[0]) != 252 or any(names != sets[0] for names in sets):
        raise ValueError("Expected the same 252 projection matrices in all checkpoints")
    for source in SOURCES.values():
        for filename in set(source.weight_map[name] for name in sets[0]):
            source.header(filename)
    workers = min(32, len(os.sched_getaffinity(0)))
    rows, errors = [], []
    print(f"Validated 252 matrices across four checkpoints; starting {workers} workers.", flush=True)
    names = sorted(sets[0], key=lambda name: (int(name.split(".")[2]), name))
    with mp.get_context("fork").Pool(workers) as pool:
        for i, (batch, rounding) in enumerate(pool.imap_unordered(measure, names), 1):
            rows.extend(batch)
            errors.append(rounding)
            if i % 12 == 0:
                print(f"Completed {i}/252 matrices.", flush=True)
    rows.sort(key=lambda row: (row["left"], row["right"], int(row["matrix"].split(".")[2]), row["matrix"]))
    summary = []
    for a, b in PAIRS:
        selected = [r for r in rows if (r["left"], r["right"]) == (a, b)]
        if {r["matrix"] for r in selected} != sets[0] or len(selected) != len(sets[0]):
            raise ValueError(f"Incomplete comparison for {a} and {b}")
        summary.append(summarize(selected, a, b))
    write_table("per_matrix.csv", rows)
    write_table("summary.csv", summary)
    overall = math.sqrt(math.fsum(e[1] for e in errors) / math.fsum(e[0] for e in errors))
    (ROOT / "inputs.json").write_text(json.dumps(dict(
        checkpoints={name: str(path) for name, path in paths.items()}, ranks=RANKS,
        matrix_count=252, stored_checkpoint_dtype="FP32", measurement_dtype="FP64",
        relative_rounding_error=overall, scaled_provenance=metadata,
    ), indent=2, ensure_ascii=False) + "\n")
    print("MATH50 SCALED COMPARISON COMPLETE", flush=True)


if __name__ == "__main__":
    main()
