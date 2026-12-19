"""Measure Science updates in the fixed Math checkpoint's singular directions."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch


def energy(tensor):
    return tensor.square().sum()


def weight_basis(weight):
    tall = weight.shape[0] >= weight.shape[1]
    short = weight if tall else weight.T
    eig, v = torch.linalg.eigh(short.T @ short)
    if eig[0] <= 0:
        raise ValueError("Reference has a degenerate thin singular basis")
    v = v.flip(1).contiguous()
    u = (short @ v) / eig.flip(0).sqrt()
    orthogonality = (u.T @ u - torch.eye(u.shape[1], device=u.device, dtype=u.dtype)).abs().max()
    if orthogonality > 1e-7:
        raise ValueError(f"Thin singular basis lost orthogonality: {orthogonality.item():.3g}")
    return (u, v) if tall else (v, u)


def update_energy(delta, u, v):
    left = u.T @ delta
    right = delta @ v
    two = left @ v
    rank = min(delta.shape)
    total = energy(delta)
    cells = {"total": total}
    for pct in (50, 90, 99):
        k = rank * pct // 100
        pp = energy(two[:k, :k])
        left_head = energy(left[:k, :])
        right_head = energy(right[:, :k])
        cells.update({
            f"p{pct}_head_to_head": pp,
            f"p{pct}_tail_to_head": left_head - pp,
            f"p{pct}_head_to_tail": right_head - pp,
            f"p{pct}_tail_to_tail": total - left_head - right_head + pp,
        })
    for side, powers in (("left", left.square().sum(1)), ("right", right.square().sum(0))):
        for decile in range(10):
            i, j = rank * decile // 10, rank * (decile + 1) // 10
            cells[f"{side}_decile_{decile + 1}"] = powers[i:j].sum()
        cells[f"{side}_null"] = total - powers.sum()
    numeric = torch.stack(tuple(cells.values())).cpu().tolist()
    if min(numeric) < -1e-8 * numeric[0]:
        raise ValueError(f"Negative block energy: {min(numeric)} of {numeric[0]}")
    return {key: max(value, 0.0) for key, value in zip(cells, numeric, strict=True)}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def measure(arm, device, part=0, parts=1):
    from verl.model_merger.svc import DEFAULT_WEIGHT_SUFFIXES, TensorSource

    paths = [Path(arm[key]) for key in ("base", "target")]
    base, target = (TensorSource(path) for path in paths)
    names = sorted(k for k in base.keys if k.endswith(DEFAULT_WEIGHT_SUFFIXES))
    target_names = sorted(k for k in target.keys if k.endswith(DEFAULT_WEIGHT_SUFFIXES))
    if len(names) != 252 or names != target_names:
        raise ValueError("Expected the same 252 Attention and MLP matrices in each checkpoint")
    shards = {
        label: {name: sha256(path / name) for name in sorted(set(source.weight_map[k] for k in names))}
        for label, path, source in zip(("base", "target"), paths, (base, target), strict=True)
    } if part == 0 else None
    if shards and arm.get("shard_sha256") and shards != arm["shard_sha256"]:
        raise ValueError("Checkpoint shard hashes disagree with the prior geometry analysis")
    rows = {}
    selected = names[part::parts]
    for index, name in enumerate(selected, 1):
        w0, w1 = (source.get_tensor(name) for source in (base, target))
        if w0.shape != w1.shape or w0.ndim != 2:
            raise ValueError(f"Invalid shape for {name}")
        storage_types = [str(t.dtype) for t in (w0, w1)]
        w0, w1 = (t.to(device=device, dtype=torch.float64) for t in (w0, w1))
        u, v = weight_basis(w0)
        delta = w1 - w0
        row = {"shape": list(w0.shape), "storage_types": storage_types, **update_energy(delta, u, v)}
        if arm.get("measure_delta_spectrum"):
            squared = torch.linalg.svdvals(delta.float()).double().square()
            total, top, bottom = torch.stack((
                squared.sum(),
                squared[:math.ceil(squared.numel() / 100)].sum(),
                squared[-(squared.numel() // 2):].sum(),
            )).cpu().tolist()
            if not math.isclose(total, row["total"], rel_tol=5e-5, abs_tol=1e-20):
                raise ValueError(f"Update spectrum energy disagrees with the direct norm for {name}")
            row.update(delta_spectrum_total=total, delta_spectrum_top1=top, delta_spectrum_bottom50=bottom)
        rows[name] = row
        if index % 8 == 0 or index == len(selected):
            print(f"{index}/{len(selected)} {name}", flush=True)
        del u, v, w0, w1
    result = {"base": str(paths[0]), "target": str(paths[1]), "shard_sha256": shards,
              "method": "FP64 smaller Gram eigendecomposition and orthogonal projections",
              "matrices": rows}
    return finalize(result, arm) if parts == 1 else result


def finalize(result, arm):
    rows = result["matrices"]
    if len(rows) != 252:
        raise ValueError(f"Expected 252 matrices, got {len(rows)}")
    pooled = {key: math.fsum(row[key] for row in rows.values()) for key in next(iter(rows.values()))
              if key not in {"shape", "storage_types"}}
    if "total_delta_energy" in arm and not math.isclose(pooled["total"], arm["total_delta_energy"], rel_tol=5e-5):
        raise ValueError("Total update energy disagrees with the prior geometry analysis")
    return {**result, "matrix_count": len(rows), "energy": pooled,
            "energy_fraction": {key: value / pooled["total"] for key, value in pooled.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--part", default=0, type=int)
    parser.add_argument("--parts", default=1, type=int)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts <= 252:
        parser.error("Expected 0 <= part < parts <= 252")
    with torch.inference_mode():
        results = measure(json.loads(args.manifest.read_text()), args.device, args.part, args.parts)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
