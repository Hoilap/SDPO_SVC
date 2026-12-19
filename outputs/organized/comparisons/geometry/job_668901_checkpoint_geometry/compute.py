"""Measure checkpoint geometry directly from the saved FSDP actor weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor

from base_cache import BaseCache
from measure_delta_spectrum import spectrum_metrics
from measure_weight_geometry import aggregate, compare, decompose
from summarize_checkpoint_svd import summarize_rows
from verl.model_merger.svc import DEFAULT_WEIGHT_SUFFIXES, TensorSource

REPO = Path("/share/home/dengkn/SDPO_SVC")
BASE = REPO.parent / "model/Qwen3-4B-Instruct-2507"
TRAINING = REPO / "outputs/sdpo_full/study-20261116-m50-s50-t50-c20/sdpo"
CACHE = REPO / "outputs/weight_geometry_cache/Qwen3-4B-Instruct-2507-r64-fp64"
STEPS = (10, 20, 30, 40, 50)
RANK = 64


def merge_weight(shards, name):
    parts = [shard[name] for shard in shards]
    first = parts[0]
    if not isinstance(first, DTensor):
        raise ValueError(f"Expected a DTensor for {name}")
    (placement,) = first.placements
    if any(part.placements != first.placements for part in parts):
        raise ValueError(f"Inconsistent FSDP placement for {name}")
    if placement.is_replicate():
        weight = first.to_local()
    elif placement.is_shard():
        weight = torch.cat([part.to_local() for part in parts], dim=placement.dim)
    else:
        raise ValueError(f"Unsupported placement for {name}: {placement}")
    if weight.shape != first.shape or weight.dtype != torch.float32:
        raise ValueError(f"Unexpected reconstructed shape or dtype for {name}: {weight.shape}, {weight.dtype}")
    return weight


@torch.no_grad()
def analyze_matrix(name, step, base, shards, cache, check_export):
    initial = base.get_tensor(name).float()
    current = merge_weight(shards, name)
    if initial.shape != current.shape:
        raise ValueError(f"Shape mismatch for {name}")
    if step == 50 and check_export:
        exported = TensorSource(TRAINING / "hf_models/01-math-raw").get_tensor(name)
        torch.testing.assert_close(current.bfloat16(), exported, atol=0, rtol=0)
        print(f"Verified BF16 rounding matches the existing HF export for {name}", flush=True)
    initial_s, initial_u, gap0 = cache.get(name, initial, decompose)
    current_s, current_u, gap1 = decompose(current, RANK)
    geometry = dict(base_relative_gap_at_r=gap0, trained_relative_gap_at_r=gap1,
                    **compare(initial_s, initial_u, current_s, current_u))
    return dict(matrix=name, geometry=geometry, spectrum=spectrum_metrics(current - initial))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, choices=STEPS, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    checkpoint = TRAINING / f"checkpoints/math/global_step_{args.step}/actor"
    world_size = json.loads((checkpoint / "fsdp_config.json").read_text())["world_size"]
    paths = [checkpoint / f"model_world_size_{world_size}_rank_{rank}.pt" for rank in range(world_size)]
    # The local training job produced these shards; DTensor serialization needs its Python types.
    shards = [torch.load(path, map_location="cpu", weights_only=False, mmap=True) for path in paths]
    base = TensorSource(BASE)
    names = sorted(name for name in base.keys if name.endswith(DEFAULT_WEIGHT_SUFFIXES))
    if len(names) != 252 or any(set(names) != {n for n in s if n.endswith(DEFAULT_WEIGHT_SUFFIXES)} for s in shards):
        raise ValueError("Expected the same 252 projection tensors in the base and every actor shard")
    cache = BaseCache(CACHE, BASE, base.shard_names, names, rank=RANK)
    if any(not (CACHE / f"{name}.pt").is_file() for name in names):
        raise ValueError("Base cache is incomplete")

    output = Path(__file__).resolve().parent / f"step_{args.step}"
    output.mkdir(exist_ok=True)
    metadata = dict(job=668901, stage="math", step=args.step, base=str(BASE), checkpoint=str(checkpoint),
                    shard_sizes={p.name: p.stat().st_size for p in paths}, checkpoint_dtype="float32",
                    cache=str(CACHE), rank=RANK, torch_version=str(torch.__version__), matrix_names=names,
                    delta_method="exact_fp32_svdvals", geometry_method="fp64_smaller_gram_eigh")
    meta_path = output / "metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError("Existing result metadata differs")
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    records_path = output / "matrices.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines()] if records_path.exists() else []
    done = {row["matrix"] for row in records}
    if len(done) != len(records) or not done.issubset(names):
        raise ValueError("Invalid existing matrix records")
    with records_path.open("a") as stream:
        executor = ThreadPoolExecutor(max_workers=args.workers)
        try:
            futures = [executor.submit(analyze_matrix, name, args.step, base, shards, cache, name == names[0])
                       for name in names if name not in done]
            for future in as_completed(futures):
                row = future.result()
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                records.append(row)
                print(f"step={args.step} matrix={len(records)}/{len(names)} {row['matrix']}", flush=True)
        finally:
            executor.shutdown(cancel_futures=True)
    spectra = {r["matrix"]: r["spectrum"] for r in records}
    geometries = {r["matrix"]: r["geometry"] for r in records}
    summary = summarize_rows(spectra, geometries)
    angles = aggregate(list(geometries.values()))
    summary["mean_matrix_nss"] = angles["per_matrix_nss"]["mean"]
    summary["p95_max_principal_angle_deg"] = angles["max_principal_angle_deg"]["p95"]
    if summary["matrix_count"] != len(names) or not all(math.isfinite(v) for v in summary.values()):
        raise ValueError("Incomplete or non-finite result")
    with (output / "geometry.csv").open("w", newline="") as stream:
        rows = [dict(matrix=n, **geometries[n]) for n in names]
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(dict(metadata=metadata, aggregate=summary), indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
