"""Measure Code boundary updates relative to the actual Code training input."""

import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
for folder in ("math_cv_676907_705318_20261205", "math50_singular_value_distribution_20261202",
               "math_cv_overview_20261202", "r_free_compare_20261128", "diagonal_effective_rank_20261210",
               "../variance/math_cv_overview_20261202", "../rescaling/r_free_compare_20261128"):
    sys.path.insert(0, str(ROOT.parent / folder))

from free_metrics import measure as measure_free
from measure_base_tail_energy import prepare
from measure_distribution import NumpySource, spectrum, statistics, write_csv
from measure_energy_ranks import measure_ranks
from prefix99 import prefix99

SUFFIXES = tuple(f".{key}_proj.weight" for key in ("q", "k", "v", "o", "gate", "up", "down"))
METRICS = ("effective_rank_energy", "directions_90", "directions_95", "directions_99",
           "prefix_cv_99", "full_cv", "fixed_tail_cv")


class ActorSource:
    """Read local shards on demand from the memory-mapped checkpoint files."""

    def __init__(self, path):
        import torch
        from torch.distributed.tensor import DTensor

        self.torch = torch
        torch.set_num_threads(1)
        shards = sorted(path.glob("model_world_size_4_rank_*.pt"))
        assert len(shards) == 4, path
        self.shards = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in shards]
        self.keys = {key for key in self.shards[0] if key.endswith(SUFFIXES)}
        for key in self.keys:
            for shard in self.shards:
                tensor = shard[key]
                assert isinstance(tensor, DTensor) and tensor.dtype == torch.float32, key
                assert len(tensor.placements) == 1 and tensor.placements[0].is_shard(0), key

    def get(self, name):
        tensors = [shard[name] for shard in self.shards]
        trained = self.torch.cat([tensor.to_local() for tensor in tensors])
        assert trained.shape == tensors[0].shape, name
        return trained.detach().double().numpy(), "torch.float32"


def analyze(matrix):
    base, base_dtype = BASE.get(matrix)
    trained, target_dtype = CODE.get(matrix)
    assert base.shape == trained.shape and base_dtype == RUN["base_dtype"], matrix
    assert target_dtype == RUN["target_dtype"], matrix
    delta = trained - base
    del trained
    singular = spectrum(delta)
    ranks = measure_ranks(matrix, singular[::-1])
    prefix = prefix99(singular)
    full = statistics(singular)
    free = measure_free(delta, prepare(base, 0.99))
    tail = statistics(free["free_singular_values"])
    assert ranks["rank99"] == prefix["prefix_rank"], matrix
    assert free["free_rank_slots"] == (len(singular) + 99) // 100, matrix
    assert math.isclose(full["measured_energy"], free["delta_energy"], rel_tol=1e-10), matrix
    assert math.isclose(tail["measured_energy"], free["free_energy"], rel_tol=1e-10), matrix
    return dict(
        job_id=RUN["job_id"], matrix=matrix, base_dtype=base_dtype, target_dtype=target_dtype,
        rank_slots=len(singular), fixed_tail_slots=free["free_rank_slots"],
        update_energy=ranks["update_energy"], fixed_tail_energy=free["free_energy"],
        effective_rank_energy=ranks["effective_rank_energy"], directions_90=ranks["rank90"],
        directions_95=ranks["rank95"], directions_99=ranks["rank99"],
        prefix_cv_99=prefix["exact_99_cv"], full_cv=full["sigma_cv"], fixed_tail_cv=tail["sigma_cv"],
    )


def main(index):
    global BASE, CODE, RUN
    RUN = json.loads((ROOT / "inputs.json").read_text())[index]
    print(f"Loading Code checkpoint {RUN['job_id']} and its training input", flush=True)
    BASE = NumpySource(RUN["base"])
    if RUN["kind"] == "actor" and os.environ.get("SDPO_CODE_ARCHIVED_ACTOR") == "1":
        from actor_archive import ArchivedActorSource

        CODE = ArchivedActorSource(Path(RUN["target"]), SUFFIXES)
    elif RUN["kind"] == "actor":
        CODE = ActorSource(Path(RUN["target"]))
    else:
        CODE = NumpySource(RUN["target"])
    names = {name for name in BASE.keys if name.endswith(SUFFIXES)}
    assert len(names) == 252 and names == {name for name in CODE.keys if name.endswith(SUFFIXES)}
    workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")), len(os.sched_getaffinity(0)))
    rows = []
    with mp.get_context("fork").Pool(workers) as pool:
        for count, row in enumerate(pool.imap_unordered(analyze, sorted(names)), 1):
            rows.append(row)
            if count % 36 == 0:
                print(f"{RUN['job_id']}: {count}/252 matrices", flush=True)
    assert len(rows) == 252 and {row["matrix"] for row in rows} == names
    path = ROOT / f"per_matrix_{RUN['job_id']}.csv"
    write_csv(path, sorted(rows, key=lambda row: row["matrix"]))
    summary = {key: RUN[key] for key in ("job_id", "method", "step", "lr", "base_dtype", "target_dtype")}
    source = "actor storage" if type(CODE).__name__ == "ArchivedActorSource" else RUN["kind"]
    summary.update(matrix_count=len(rows), **{key: mean(row[key] for row in rows) for key in METRICS},
                   prefix_and_full_source=f"{source} checkpoint, FP64 Gram, {path.name}")
    write_csv(ROOT / f"summary_{RUN['job_id']}.csv", [summary])


if __name__ == "__main__":
    main(int(sys.argv[1]))
