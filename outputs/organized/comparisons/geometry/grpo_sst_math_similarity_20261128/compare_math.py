"""Bound alignment of the Math50 updates from their fixed-base block energies."""

import csv
import math
import statistics
from pathlib import Path


OUTPUT = Path(__file__).resolve().parent
SOURCE = OUTPUT.parent / "r_free_compare_20261128" / "per_matrix.csv"
CHECKPOINTS = ("668499", "674031", "669355-50")


def load(precision):
    energies = {checkpoint: {} for checkpoint in CHECKPOINTS}
    with SOURCE.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["precision"] != precision:
                continue
            checkpoint = energies[row["checkpoint"]]
            matrix = row["matrix"]
            total = float(row["delta_energy"])
            free = float(row["free_energy"])
            if matrix in checkpoint or row["status"] != "computed" or not 0 <= free <= total or total == 0:
                raise ValueError(f"Invalid block energies for {row['checkpoint']} / {matrix}")
            checkpoint[matrix] = (free, total - free)
    first = energies[CHECKPOINTS[0]]
    if len(first) != 252 or any(first.keys() != group.keys() for group in energies.values()):
        raise ValueError(f"Expected the same 252 matrices for all {precision} checkpoints")
    return energies


def sum_blocks(blocks):
    return tuple(math.fsum(block) for block in zip(*blocks))


def bound(left, right):
    inner_product_bound = math.fsum(math.sqrt(a * b) for a, b in zip(left, right))
    return inner_product_bound / math.sqrt(sum(left) * sum(right))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    summaries, matrices = [], []
    for precision in ("FP32", "BF16"):
        energies = load(precision)
        for left_id, right_id in (("668499", "674031"), ("668499", "669355-50"), ("669355-50", "674031")):
            left, right = energies[left_id], energies[right_id]
            left_total, right_total = sum_blocks(left.values()), sum_blocks(right.values())
            inner = math.fsum(math.sqrt(a * b) for name in left for a, b in zip(left[name], right[name]))
            split_bound = inner / math.sqrt(sum(left_total) * sum(right_total))
            pooled_bound = bound(left_total, right_total)
            if not 0 <= split_bound <= pooled_bound + 1e-12 or pooled_bound > 1 + 1e-12:
                raise ValueError("Invalid Cauchy–Schwarz bounds")
            matrix_bounds = {name: bound(left[name], right[name]) for name in sorted(left)}
            pair = dict(precision=precision, left=left_id, right=right_id)
            for name, value in matrix_bounds.items():
                matrices.append(dict(**pair, matrix=name, left_delta_energy=sum(left[name]),
                                     right_delta_energy=sum(right[name]),
                                     left_free_fraction=left[name][0] / sum(left[name]),
                                     right_free_fraction=right[name][0] / sum(right[name]),
                                     absolute_cosine_upper_bound=value))
            summaries.append(dict(**pair, matrix_count=len(left), left_delta_frobenius=math.sqrt(sum(left_total)),
                                  right_delta_frobenius=math.sqrt(sum(right_total)),
                                  left_free_fraction=left_total[0] / sum(left_total),
                                  right_free_fraction=right_total[0] / sum(right_total),
                                  pooled_block_bound=pooled_bound, matrix_split_bound=split_bound,
                                  min_angle_deg=math.degrees(math.acos(min(1, split_bound))),
                                  median_matrix_bound=statistics.median(matrix_bounds.values()),
                                  max_matrix_bound=max(matrix_bounds.values()),
                                  matrices_bound_below_point_one=sum(value < 0.1 for value in matrix_bounds.values())))
    write_csv(OUTPUT / "alignment_bounds.csv", summaries)
    write_csv(OUTPUT / "matrix_alignment_bounds.csv", matrices)


if __name__ == "__main__":
    main()
