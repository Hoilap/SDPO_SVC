#!/usr/bin/env bash
set -euo pipefail
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export PYTHONPATH=/share/home/dengkn/SDPO_SVC
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export PYTHONUNBUFFERED=1
python - <<'PY'
import math

import torch
from measure import update_energy, weight_basis
for shape in [(20, 13), (13, 20)]:
    torch.manual_seed(42)
    w = torch.randn(*shape, dtype=torch.float64, device="cuda")
    d = torch.randn_like(w)
    u, _, vt = torch.linalg.svd(w)
    coords = u.T @ d @ vt.T
    report = update_energy(d, *weight_basis(w))
    for pct in (50, 90, 99):
        k = min(shape) * pct // 100
        for tag, block in {
            "head_to_head": coords[:k, :k],
            "tail_to_head": coords[:k, k:],
            "head_to_tail": coords[k:, :k],
            "tail_to_tail": coords[k:, k:],
        }.items():
            actual = report[f"p{pct}_{tag}"]
            expected = block.square().sum().item()
            if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"{shape}, p{pct}, {tag}: {actual} != {expected}")
print("Projection cross-check passed for both rectangular orientations")
PY
for arm in "$@"; do
  echo "Arm ${arm}"
  python measure.py "${arm}-input.json" "${arm}-result.json"
done
