"""Compare the three archived FP32 Math50 updates on the shared base."""

import csv
import multiprocessing as mp
import os
from pathlib import Path

from launch import ROOT, OUT, read, write
from spectra import NumpySource, RANK, aggregate, analyze, spectrum_record


def measure(name):
    from scipy.linalg import svdvals

    base, _ = BASE.get(name)
    rows = []
    for key, model in MODELS.items():
        math, dtype = model.get(name)
        assert dtype == "torch.float32" and math.shape == base.shape
        geometry = analyze(base, math, RANK, [])
        delta = spectrum_record(svdvals((math - base).astype("float32"), check_finite=False))
        rows.append(dict(model=key, matrix=name, math_update=delta, math_weight=geometry))
    return rows


def main():
    global BASE, MODELS

    shared = read(ROOT / "inputs.json")
    BASE = NumpySource(shared["base"])
    paths = {
        "grpo": read(ROOT / "grpo-sdpo/preflight.json")["math_fp32"],
        "sst": read(ROOT / "sst-sdpo/preflight.json")["math_fp32"],
        "sdpo": OUT / "r_free_compare_20261128/669355-50/fp32_projections",
    }
    MODELS = {key: NumpySource(path) for key, path in paths.items()}
    names = sorted(MODELS["grpo"].keys)
    assert len(names) == 252 and all(model.keys == set(names) for model in MODELS.values())
    result = {key: [] for key in MODELS}
    with mp.get_context("fork").Pool(min(24, len(os.sched_getaffinity(0)))) as workers:
        for i, rows in enumerate(workers.imap_unordered(measure, names), 1):
            for row in rows:
                result[row["model"]].append(row)
            if i % 36 == 0:
                print(f"MATH SPECTRA {i}/252", flush=True)
    for rows in result.values():
        rows.sort(key=lambda row: row["matrix"])
    summary = [dict(math_method=key, model_path=str(paths[key]), math_lr=1e-5 if key == "sst" else 1e-6,
                    **aggregate(rows, "math_update", "math_weight"))
               for key, rows in result.items()]
    write(ROOT / "math50_fp32_matrices.json", result)
    with (ROOT / "math50_fp32_geometry.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print("MATH SPECTRA COMPLETE", flush=True)


if __name__ == "__main__":
    main()
