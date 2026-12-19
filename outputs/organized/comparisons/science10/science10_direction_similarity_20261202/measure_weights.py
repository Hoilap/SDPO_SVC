"""Compare principal subspaces of the actual Science10 and Science50 weights."""
import csv
import math
import multiprocessing
import os

import numpy as np

from measure_parallel import ARMS, RANKS, ROOT, SUFFIXES, dominant, prepare


def weight_stats(w10, w50):
    u10, v10, s10, next10 = dominant(w10)
    u50, v50, s50, next50 = dominant(w50)
    result = {}
    for side, early, late in (("left", u10, u50), ("right", v10, v50)):
        for k in RANKS:
            a, b = early[:, :k], late[:, :k]
            residual = a - b @ (b.T @ a)
            rms = float(np.linalg.norm(residual) / math.sqrt(k))
            result[f"{side}_rms_sin_{k}"] = rms
            if k in (1, 64):
                maximum = np.clip(np.linalg.norm(residual, ord=2), 0, 1)
                result[f"{side}_max_angle_deg_{k}"] = float(np.degrees(np.arcsin(maximum)))
    for k in RANKS:
        result[f"gap10_{k}"] = float(1 - next10[k-1]/s10[k-1])
        result[f"gap50_{k}"] = float(1 - next50[k-1]/s50[k-1])
    return result


def measure(task):
    arm, name = task
    sources = SOURCES[arm]
    early, late = (sources[label].get(name)[0] for label in ("science10", "science50"))
    return dict(arm=arm, matrix=name, **weight_stats(early, late))


def main():
    global SOURCES
    SOURCES = {}
    jobs = []
    for arm in ARMS:
        inputs, _ = prepare(arm, *ARMS[arm])
        SOURCES[arm] = {label: inputs[label] for label in ("science10", "science50")}
        early, late = [{n for n in source.keys if n.endswith(SUFFIXES)} for source in SOURCES[arm].values()]
        if len(early) != 252 or early != late:
            raise ValueError(f"Incompatible projection matrices for {arm}")
        jobs.extend((arm, n) for n in sorted(early))
    rows = []
    with multiprocessing.get_context("fork").Pool(min(len(os.sched_getaffinity(0)), 48)) as pool:
        for index, result in enumerate(pool.imap_unordered(measure, jobs), 1):
            rows.append(result)
            if index % 36 == 0:
                print(f"Completed {index}/{len(jobs)} raw weights", flush=True)
    rows.sort(key=lambda r: (r["arm"], r["matrix"]))
    with (ROOT / "weights_per_matrix.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
