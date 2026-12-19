#!/usr/bin/env bash
#SBATCH --job-name=rfree-extra
#SBATCH --partition=gpu_ai,gpu_chen
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --array=0-15
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python_bin=/share/home/dengkn/miniconda3/envs/sdpo/bin/python
"$python_bin" validate.py
"$python_bin" bf16.py "$SLURM_ARRAY_TASK_ID"
