"""Measure weight spectral shifts and top-r left-subspace principal angles.

Uses double-precision symmetric eigendecomposition of the smaller Gram matrix.
Checkpoints are read only. Per-matrix records allow interrupted runs to resume.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from verl.model_merger.svc import DEFAULT_WEIGHT_SUFFIXES, TensorSource


def decompose(weight, rank):
    weight = weight.double()
    left = weight.shape[0] <= weight.shape[1]
    gram = weight @ weight.T if left else weight.T @ weight
    eigenvalues, vectors = torch.linalg.eigh(gram)
    eigenvalues = eigenvalues.flip(0)
    singular = eigenvalues.clamp_min(0).sqrt()
    if singular[rank - 1] <= singular[0] * 1e-10:
        raise ValueError("Top-r subspace contains numerically zero singular values")
    vectors = vectors[:, -rank:].flip(1)
    basis = vectors if left else (weight @ vectors) / singular[:rank]
    basis = torch.linalg.qr(basis, mode="reduced").Q
    gap = ((singular[rank - 1] - singular[rank]) / singular[rank - 1]).item() if rank < len(singular) else None
    return singular, basis, gap


def compare(initial_s, initial_u, current_s, current_u):
    change_sq = (current_s - initial_s).square().sum().item()
    base_sq = initial_s.square().sum().item()
    cosines = torch.linalg.svdvals(initial_u.T @ current_u).clamp(0, 1)
    return dict(spectral_change_sq=change_sq, base_energy=base_sq,
                nss=math.sqrt(change_sq / base_sq),
                max_principal_angle_deg=math.degrees(math.acos(cosines[-1].item())))


def describe(values):
    values = sorted(values)
    n = len(values)
    def percentile(p):
        x = (n - 1) * p
        i = int(x)
        return values[i] + (values[min(i + 1, n - 1)] - values[i]) * (x - i)
    return dict(mean=math.fsum(values) / n, median=percentile(.5),
                p95=percentile(.95), max=values[-1], min=values[0])


def aggregate(rows):
    return dict(matrix_count=len(rows),
                pooled_nss=math.sqrt(math.fsum(r["spectral_change_sq"] for r in rows) /
                                     math.fsum(r["base_energy"] for r in rows)),
                per_matrix_nss=describe([r["nss"] for r in rows]),
                max_principal_angle_deg=describe([r["max_principal_angle_deg"] for r in rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Existing component_analysis.json specifying the four models")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.rank <= 0:
        parser.error("rank must be positive")
    manifest = json.loads(args.manifest.read_text())["models"]
    bases = {m["base"] for m in manifest.values()}
    if len(bases) != 1:
        raise ValueError("Models have different bases")
    base = TensorSource(Path(next(iter(bases))))
    sources = {label: TensorSource(Path(m["trained"])) for label, m in manifest.items()}
    names = sorted(k for k in base.keys if k.endswith(DEFAULT_WEIGHT_SUFFIXES))
    for label, source in sources.items():
        if {k for k in source.keys if k.endswith(DEFAULT_WEIGHT_SUFFIXES)} != set(names):
            raise ValueError(f"Projection matrix names differ for {label}")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(rank=args.rank, method="fp64_smaller_gram_eigh", models=manifest,
                    torch_version=str(torch.__version__), matrix_names=names,
                    definition="SVD of W itself, not delta W. Per-matrix NSS uses the full sorted singular-value vector; angles use top-r left singular subspaces. Pooled NSS is sqrt(sum spectral_change_sq / sum base_energy).")
    meta_path = args.output / "metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError("Cannot resume with different metadata")
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    records_path = args.output / "matrices.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines()] if records_path.exists() else []
    done = {(r["model"], r["matrix"]) for r in records}
    with torch.no_grad(), records_path.open("a") as stream:
        for index, name in enumerate(names):
            if all((label, name) in done for label in sources):
                continue
            initial = base.get_tensor(name).to(args.device, torch.float64)
            if args.rank > min(initial.shape):
                raise ValueError(f"rank exceeds matrix dimensions: {name}")
            initial_s, initial_u, base_gap = decompose(initial, args.rank)
            for label, source in sources.items():
                if (label, name) in done:
                    continue
                current = source.get_tensor(name).to(args.device, torch.float64)
                if current.shape != initial.shape:
                    raise ValueError(f"Shape mismatch: {label} {name}")
                current_s, current_u, trained_gap = decompose(current, args.rank)
                row = dict(model=label, matrix=name, shape=list(initial.shape),
                           base_relative_gap_at_r=base_gap, trained_relative_gap_at_r=trained_gap,
                           **compare(initial_s, initial_u, current_s, current_u))
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                records.append(row)
                print(f"{index+1}/{len(names)} {label} {name}: NSS={row['nss']:.8g}, angle={row['max_principal_angle_deg']:.6g} deg", flush=True)
                del current, current_s, current_u
            del initial, initial_s, initial_u
    summary = dict(metadata=metadata, models={})
    for label in sources:
        rows = [r for r in records if r["model"] == label]
        if len(rows) != len(names):
            raise ValueError("Incomplete result")
        summary["models"][label] = aggregate(rows)
        summary["models"][label]["projections"] = {
            suffix.removesuffix(".weight"): aggregate([r for r in rows if r["matrix"].endswith(suffix)])
            for suffix in DEFAULT_WEIGHT_SUFFIXES}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output / "matrices.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(summary["models"], indent=2), flush=True)


if __name__ == "__main__":
    main()
