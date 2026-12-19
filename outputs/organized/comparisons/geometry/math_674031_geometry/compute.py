"""Measure 674031's final Math export against the cached Qwen3 base."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import torch

from base_cache import BaseCache
from measure_delta_spectrum import spectrum_metrics
from measure_weight_geometry import compare, decompose
from verl.model_merger.svc import DEFAULT_WEIGHT_SUFFIXES, TensorSource

REPO = Path("/share/home/dengkn/SDPO_SVC")
STUDY = REPO / "outputs/sdpo_sst_refresh10/study-20261119-m50-s50"
BASE = REPO.parent / "model/Qwen3-4B-Instruct-2507"
CACHE = REPO / "outputs/weight_geometry_cache/Qwen3-4B-Instruct-2507-r64-fp64"
JOB = 674031
STEP = 50
RANK = 64
PARTS = 16


def storage_types(root, shard_names, names):
    expected = set(names)
    types = {}
    for shard in sorted(shard_names):
        with (root / shard).open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(size))
        types.update({name: spec["dtype"] for name, spec in header.items() if name in expected})
    if set(types) != expected:
        raise ValueError(f"Missing safetensors projection headers at {root}")
    return dict(Counter(types.values()))


@torch.no_grad()
def analyze(name, base, trained, cache):
    initial = base.get_tensor(name).float()
    current = trained.get_tensor(name).float()
    if initial.shape != current.shape:
        raise ValueError(f"Shape mismatch for {name}")
    delta = current - initial
    spectrum = spectrum_metrics(delta)
    direct_norm = torch.linalg.vector_norm(delta.double()).item()
    if not math.isclose(direct_norm, spectrum["delta_norm"], rel_tol=1e-5, abs_tol=1e-12):
        raise ValueError(f"Update spectrum and direct Frobenius norm disagree for {name}")
    initial_s, initial_u, gap0 = cache.get(name, initial, decompose)
    if initial_s.shape != (min(initial.shape),):
        raise ValueError(f"Invalid cached spectrum dimensions for {name}")
    current_s, current_u, gap1 = decompose(current, RANK)
    geometry = dict(base_relative_gap_at_r=gap0, trained_relative_gap_at_r=gap1,
                    **compare(initial_s, initial_u, current_s, current_u))
    return dict(matrix=name, spectrum=spectrum, geometry=geometry, direct_delta_norm=direct_norm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, choices=range(PARTS))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    part = args.task
    model = STUDY / "sdpo/hf_models/01-math-raw"
    completion = json.loads((STUDY / "sdpo/math_complete.json").read_text())
    provenance = json.loads((STUDY / "sdpo/provenance.json").read_text())
    if (
        completion["model"] != str(model)
        or completion["step"] != STEP
        or provenance["job_id"] != str(JOB)
        or provenance["plan"]["base_model"] != str(BASE)
    ):
        raise ValueError(f"Math export provenance mismatch for {JOB}")
    base, trained = TensorSource(BASE), TensorSource(model)
    names = sorted(name for name in base.keys if name.endswith(DEFAULT_WEIGHT_SUFFIXES))
    if len(names) != 252 or set(names) != {name for name in trained.keys if name.endswith(DEFAULT_WEIGHT_SUFFIXES)}:
        raise ValueError("Expected 252 matching projection matrices")
    if not (CACHE / "manifest.json").is_file() or any(not (CACHE / f"{n}.pt").is_file() for n in names):
        raise ValueError("Existing base cache is incomplete")
    cache = BaseCache(CACHE, BASE, base.shard_names, names, rank=RANK)

    selected = names[part::PARTS]
    output = Path(__file__).resolve().parent / str(JOB) / f"part_{part}"
    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(job=JOB, stage="math", step=STEP, checkpoint_type="raw", base=str(BASE), trained=str(model),
                    trained_storage=storage_types(model, trained.shard_names, names),
                    base_storage=storage_types(BASE, base.shard_names, names),
                    cache=str(CACHE), rank=RANK, part=part, parts=PARTS, matrix_names=selected,
                    torch_version=str(torch.__version__), delta_method="exact_fp32_svdvals",
                    geometry_method="fp64_smaller_gram_eigh")
    meta_path = output / "metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError(f"Existing metadata differs at {output}")
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    records_path = output / "matrices.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines()] if records_path.exists() else []
    done = {row["matrix"] for row in records}
    if len(done) != len(records) or not done.issubset(selected):
        raise ValueError(f"Invalid resume state at {output}")

    with records_path.open("a") as stream, ThreadPoolExecutor(max_workers=args.workers) as executor:
        rows = executor.map(lambda name: analyze(name, base, trained, cache), (n for n in selected if n not in done))
        for index, row in enumerate(rows, start=len(done) + 1):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(f"{JOB} part={part} matrix={index}/{len(selected)} {row['matrix']}", flush=True)


if __name__ == "__main__":
    main()
