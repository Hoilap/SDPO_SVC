"""Measure the energy effective rank of a Science or ToolUse stage update."""

import json
import math
import mmap
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
for folder in ("math50_singular_value_distribution_20261202", "math_cv_overview_20261202"):
    sys.path.insert(0, str(ROOT.parent / folder))

if cached_base := os.environ.get("SDPO_DIAGONAL_BASE"):
    numeric_cache = Path(cached_base).parent / "numeric"
    if numeric_cache.is_dir():
        sys.path.insert(0, str(numeric_cache))

import numpy as np
import scipy.linalg  # Load the eigensolver once before the workers fork.

from actor_archive import ArchivedActorSource
from measure_distribution import NumpySource, spectrum, write_csv
from measure_energy_ranks import measure_ranks

SUFFIXES = tuple(f".{key}_proj.weight" for key in ("q", "k", "v", "o", "gate", "up", "down"))


class MappedSource(NumpySource):
    def get(self, name):
        filename = self.weight_map[name]
        header, offset = self.header(filename)
        spec = header[name]
        start, end = spec["data_offsets"]
        dtype, label = {"BF16": ("<u2", "torch.bfloat16"), "F32": ("<f4", "torch.float32")}[spec["dtype"]]
        assert end - start == math.prod(spec["shape"]) * np.dtype(dtype).itemsize, name
        with (self.root / filename).open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            assert offset + end <= len(mapped), (name, filename)
            values = np.ndarray(spec["shape"], dtype=dtype, buffer=mapped, offset=offset + start)
            if label == "torch.bfloat16":
                values = (values.astype(np.uint32) << 16).view(np.float32)
            result = values.astype(np.float64)
            del values
        assert np.isfinite(result).all(), name
        return result, label


def measure(matrix):
    base, base_dtype = BASE.get(matrix)
    end, end_dtype = END.get(matrix)
    assert base.shape == end.shape and end_dtype == "torch.float32", matrix
    delta = end - base
    ranks = measure_ranks(matrix, spectrum(delta)[::-1])
    assert math.isclose(ranks["update_energy"], float(np.einsum("ij,ij->", delta, delta)), rel_tol=1e-10), matrix
    return dict(matrix=matrix, base_dtype=base_dtype, end_dtype=end_dtype,
                update_energy=ranks["update_energy"], effective_rank_energy=ranks["effective_rank_energy"])


def run(index):
    global BASE, END
    item = json.loads((ROOT / "stage_inputs.json").read_text())[index]
    key = item["key"]
    print(f"Loading {key}", flush=True)
    BASE = MappedSource(os.environ.get("SDPO_DIAGONAL_BASE", item["base"]))
    target = Path(os.environ.get("SDPO_DIAGONAL_TARGET", item["target"]))
    END = ArchivedActorSource(target, SUFFIXES) if item["kind"] == "actor" else MappedSource(target)
    expected = {name for name in BASE.keys if name.endswith(SUFFIXES)}
    assert len(expected) == 252 and expected == {name for name in END.keys if name.endswith(SUFFIXES)}
    checkpoint = ROOT / f"partial_{key}.jsonl"
    rows = [json.loads(line) for line in checkpoint.read_text().splitlines()] if checkpoint.exists() else []
    completed = {row["matrix"] for row in rows}
    assert len(rows) == len(completed) and completed <= expected, key
    names = sorted(expected - completed, key=lambda name: (int(name.split(".")[2]), name))
    workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")), len(os.sched_getaffinity(0)))
    with checkpoint.open("a") as stream, mp.get_context("fork").Pool(workers) as pool:
        for row in pool.imap_unordered(measure, names):
            rows.append(row)
            stream.write(json.dumps(row) + "\n")
            if len(rows) % 12 == 0:
                stream.flush()
            if len(rows) % 36 == 0:
                print(f"{key} {len(rows)}/252", flush=True)
    assert len(rows) == 252 and {row["matrix"] for row in rows} == expected
    write_csv(ROOT / f"per_matrix_{key}.csv", sorted(rows, key=lambda row: row["matrix"]))
    write_csv(ROOT / f"rank_{key}.csv", [dict(key=key, matrix_count=252,
              effective_rank_energy=mean(row["effective_rank_energy"] for row in rows))])


if __name__ == "__main__":
    run(int(sys.argv[1]))
