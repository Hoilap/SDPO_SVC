"""Complement the 673997 Math50 overview with its fixed-base free-block CV."""

import csv
import math
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
sys.path.insert(0, str(OUT / "math50_singular_value_distribution_20261202"))
from measure_distribution import NumpySource, statistics, write_csv

sys.path.insert(0, str(OUT / "r_free_compare_20261128"))
from measure_base_tail_energy import prepare
from free_metrics import measure

BASE_PATH = Path("/share/home/dengkn/model/Qwen3-4B-Instruct-2507")
TARGET_PATH = OUT / "two_sdpo_experiments/study-20261116-m10s10-m50s50/rescaling-g1p1-m50-s50-20261119/hf_models/01-math"


def analyze(matrix):
    base, _ = BASE.get(matrix)
    current, precision = TARGET.get(matrix)
    assert precision == "torch.float32" and base.shape == current.shape
    result = measure(current-base, prepare(base, .99))
    moments = statistics(result["free_singular_values"])
    assert moments["slots"] == result["free_rank_slots"]
    assert math.isclose(moments["measured_energy"], result["free_energy"], rel_tol=1e-12)
    return dict(matrix=matrix, free_cv=moments["sigma_cv"], free_energy=result["free_energy"],
                delta_energy=result["delta_energy"], free_slots=moments["slots"])


def main():
    global BASE, TARGET

    BASE, TARGET = NumpySource(BASE_PATH), NumpySource(TARGET_PATH)
    suffixes = tuple(f".{p}_proj.weight" for p in ("q", "k", "v", "o", "gate", "up", "down"))
    names = {name for name in BASE.keys if name.endswith(suffixes)}
    assert len(names) == 252 and names <= TARGET.keys
    with mp.get_context("fork").Pool(min(32, len(os.sched_getaffinity(0)))) as workers:
        rows = []
        for i,row in enumerate(workers.imap_unordered(analyze, sorted(names)), 1):
            rows.append(row)
            if i % 36 == 0:
                print(f"FIXED FREE CV {i}/252", flush=True)
    rows.sort(key=lambda row: row["matrix"])
    assert len(rows) == 252
    write_csv(ROOT / "673997_free_per_matrix.csv", rows)
    print("COMPLETED", mean(row["free_cv"] for row in rows), flush=True)


if __name__ == "__main__":
    main()
