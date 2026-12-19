#!/usr/bin/env bash
#SBATCH --job-name=rfree-extra
#SBATCH --partition=gpu_ai,gpu_chen
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python_bin=/share/home/dengkn/miniconda3/envs/sdpo/bin/python
"$python_bin" fp32.py
