#!/usr/bin/env bash
#SBATCH --job-name=full-left-check
#SBATCH --partition=gpu_ai,gpu_chen
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec /share/home/dengkn/miniconda3/envs/sdpo/bin/python validate.py
