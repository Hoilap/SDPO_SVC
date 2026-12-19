"""Measure two-sided update energy outside a fixed base's protected SVD space.

For high protection, use the short-side tail and preserve the long-side null
space via a Cholesky solve. This avoids full long-side singular vectors and
subtraction of nearly equal energies. All projections use FP64.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh


def prepare(weight, protection):
    tall = weight.shape[0] >= weight.shape[1]
    w = np.ascontiguousarray(weight if tall else weight.T, dtype=np.float64)
    rank = w.shape[1]
    k = math.floor(protection * rank)
    if not 0 < k < rank:
        raise ValueError("Protection must leave nonempty protected and tail spaces")
    gram = w.T @ w
    eigenvalues, tail = eigh(gram, subset_by_index=(0, rank - k - 1), driver="evr")
    if eigenvalues[0] <= 0:
        raise ValueError("Base is rank deficient; use direct full SVD instead")
    long_tail = (w @ tail) / np.sqrt(eigenvalues)
    error = np.max(np.abs(long_tail.T @ long_tail - np.eye(rank - k)))
    if error > 1e-8:
        raise ValueError(f"Tail basis orthogonality error: {error}")
    return tall, w, tail, long_tail, cho_factor(gram), k, float(error)


def measure(delta, basis):
    tall, w, short_tail, long_tail, factor, k, error = basis
    d = np.ascontiguousarray(delta if tall else delta.T, dtype=np.float64)
    reduced = d @ short_tail
    # Long-side free space = null(W.T) plus the thin-SVD tail.
    if w.shape[0] == w.shape[1]:
        projected = long_tail.T @ reduced
    else:
        projected = reduced - w @ cho_solve(factor, w.T @ reduced)
        projected += long_tail @ (long_tail.T @ reduced)
    total = float(np.einsum("ij,ij->", d, d))
    tail = float(np.einsum("ij,ij->", projected, projected))
    if tail > total * (1 + 1e-8):
        raise ValueError("Projected energy exceeds total energy")
    return dict(k=k, delta_energy=total, tail_energy=tail,
                tail_energy_fraction=tail / total if total else None,
                basis_orthogonality_error=error)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--part", type=int)
    p.add_argument("--parts", type=int, default=16)
    p.add_argument("--protection", type=float, default=.99)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    if args.part is None:
        rows = []
        for part in range(args.parts):
            rows.extend(json.loads(line) for line in (args.output / f"part-{part}.jsonl").read_text().splitlines())
        model_order = {m["checkpoint"]: i for i, m in enumerate(manifest["models"])}
        projection_order = {f"{name}_proj": i for i, name in enumerate(("q", "k", "v", "o", "gate", "up", "down"))}
        rows.sort(key=lambda r: (model_order[r["checkpoint"]], int(r["matrix"].split(".")[2]),
                                 projection_order[r["matrix"].split(".")[-2]]))
        results = []
        for model in manifest["models"]:
            selected = [r for r in rows if r["checkpoint"] == model["checkpoint"]]
            if len(selected) != 252 or len({r["matrix"] for r in selected}) != 252:
                raise ValueError(f"Incomplete coverage: {model['checkpoint']}")
            total = math.fsum(r["delta_energy"] for r in selected)
            tail = math.fsum(r["tail_energy"] for r in selected)
            results.append(dict(checkpoint=model["checkpoint"], step=model["step"],
                                storage_dtype=",".join(sorted({r["storage_dtype"] for r in selected})),
                                matrix_count=len(selected), delta_energy=total, tail_energy=tail,
                                tail_energy_fraction=tail / total if total else None,
                                mean_matrix_fraction=float(np.mean([r["tail_energy_fraction"] for r in selected if r["delta_energy"]]))))
        identities = {}
        for row in rows:
            identity = (row["base_sha256"], tuple(row["shape"]), row["k"])
            if row["matrix"] in identities and identities[row["matrix"]] != identity:
                raise ValueError(f"Base identity differs for {row['matrix']}")
            identities[row["matrix"]] = identity
            if row["k"] != math.floor(args.protection * min(row["shape"])):
                raise ValueError("Protected rank does not match the requested fraction")
        if len(identities) != 252:
            raise ValueError("Expected the same 252 base matrices across checkpoints")
        payload = dict(manifest=manifest, protection=args.protection,
                       method="FP64 short Gram tail eigenvectors, Cholesky null-space residual",
                       results=results, matrices=rows)
        (args.output / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
        with (args.output / "results.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        fields = ["checkpoint", "matrix", "shape", "k", "storage_dtype", "delta_energy",
                  "tail_energy", "tail_energy_fraction", "basis_orthogonality_error"]
        with (args.output / "per_matrix.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        for group in ("layer", "projection"):
            grouped = {}
            for row in rows:
                label = row["matrix"].split(".")[2 if group == "layer" else -2]
                entry = grouped.setdefault((row["checkpoint"], label), [])
                entry.append(row)
            grouped_rows = []
            for (checkpoint, label), entries in grouped.items():
                total = math.fsum(row["delta_energy"] for row in entries)
                tail = math.fsum(row["tail_energy"] for row in entries)
                grouped_rows.append(dict(checkpoint=checkpoint, **{group: label},
                                         matrix_count=len(entries), delta_energy=total, tail_energy=tail,
                                         tail_energy_fraction=tail / total if total else None))
            with (args.output / f"by_{group}.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=list(grouped_rows[0]))
                writer.writeheader()
                writer.writerows(grouped_rows)
        print(json.dumps(results, indent=2))
        return
    import torch
    from verl.model_merger.svc import TensorSource, DEFAULT_WEIGHT_SUFFIXES
    torch.set_num_threads(args.threads)
    base = TensorSource(Path(manifest["base"]))
    sources = {m["checkpoint"]: TensorSource(Path(m["path"])) for m in manifest["models"]}
    names = sorted(n for n in base.keys if n.endswith(DEFAULT_WEIGHT_SUFFIXES))
    if len(names) != 252 or any(sorted(n for n in s.keys if n.endswith(DEFAULT_WEIGHT_SUFFIXES)) != names for s in sources.values()):
        raise ValueError("Expected 252 matching projection matrices")
    out = args.output / f"part-{args.part}.jsonl"
    done = {(r["matrix"], r["checkpoint"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    with out.open("a") as f:
        for name in names[args.part::args.parts]:
            if all((name, ckpt) in done for ckpt in sources):
                continue
            w = base.get_tensor(name).double().numpy()
            basis = prepare(w, args.protection)
            for checkpoint, source in sources.items():
                if (name, checkpoint) in done:
                    continue
                tensor = source.get_tensor(name)
                current = tensor.double().numpy()
                if current.shape != w.shape:
                    raise ValueError(f"Shape mismatch: {checkpoint}/{name}")
                row = dict(matrix=name, checkpoint=checkpoint, shape=list(w.shape),
                           storage_dtype=str(tensor.dtype), base_sha256=hashlib.sha256(w.tobytes()).hexdigest(),
                           target_sha256=hashlib.sha256(current.tobytes()).hexdigest(),
                           **measure(current - w, basis))
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
            print(f"DONE {name}", flush=True)


if __name__ == "__main__":
    main()
