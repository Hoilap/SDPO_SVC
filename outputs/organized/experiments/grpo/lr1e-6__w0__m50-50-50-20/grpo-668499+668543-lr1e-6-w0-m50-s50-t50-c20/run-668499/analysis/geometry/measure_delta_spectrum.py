"""Exact per-matrix SVD of W_trained - W_base; no checkpoint mutation."""

import argparse
import json
import math
from pathlib import Path

import torch

from verl.model_merger.svc import DEFAULT_WEIGHT_SUFFIXES, TensorSource


def spectrum_metrics(delta, tail_fraction=0.5):
    if delta.ndim != 2 or not 0 < tail_fraction < 1:
        raise ValueError("Expected a matrix and tail_fraction in (0,1)")
    singular = torch.linalg.svdvals(delta.float())
    # Bottom floor(fraction * min(m,n)) singular values; at least one.
    count = max(1, math.floor(tail_fraction * singular.numel()))
    energy = singular.double().square()
    total, tail = energy.sum().item(), energy[-count:].sum().item()
    return dict(shape=list(delta.shape), rank_slots=singular.numel(), tail_slots=count,
                delta_norm=math.sqrt(total), tail_norm=math.sqrt(tail),
                tail_energy_fraction=tail / total if total else 0.,
                stable_rank=total / energy[0].item() if total else 0.,
                singular_values=singular.cpu().tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tail-fraction", type=float, default=0.5)
    args = parser.parse_args()
    base, trained = TensorSource(args.base), TensorSource(args.trained)
    names = sorted(k for k in trained.keys if k.endswith(DEFAULT_WEIGHT_SUFFIXES))
    if not names or any(k not in base.keys for k in names):
        raise ValueError("No matching projection weights, or missing weights in base")
    reports = {}
    with torch.no_grad():
        for name in names:
            initial = base.get_tensor(name).to(args.device, torch.float32)
            current = trained.get_tensor(name).to(args.device, torch.float32)
            if initial.shape != current.shape:
                raise ValueError(f"Shape mismatch: {name}")
            reports[name] = spectrum_metrics(current - initial, args.tail_fraction)
            print(f"{name}: tail_norm={reports[name]['tail_norm']:.6g}", flush=True)
            del initial, current
    total = sum(row["delta_norm"] ** 2 for row in reports.values())
    tail = sum(row["tail_norm"] ** 2 for row in reports.values())
    result = dict(base=str(args.base.resolve()), trained=str(args.trained.resolve()),
                  method="exact_fp32_svdvals", tail_fraction=args.tail_fraction,
                  aggregate=dict(delta_norm=math.sqrt(total), tail_norm=math.sqrt(tail),
                                 tail_energy_fraction=tail / total if total else 0.),
                  matrices=reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
