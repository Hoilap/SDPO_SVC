#!/usr/bin/env bash
set -euo pipefail
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export PYTHONPATH=/share/home/dengkn/SDPO_SVC
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1
parts=16
arms=(669355 668499)
arm=${arms[SLURM_ARRAY_TASK_ID % 2]}
part=$((SLURM_ARRAY_TASK_ID / 2))
exec python measure.py "${arm}-input.json" "${arm}-part-${part}.json" --device cpu --part "$part" --parts "$parts"
