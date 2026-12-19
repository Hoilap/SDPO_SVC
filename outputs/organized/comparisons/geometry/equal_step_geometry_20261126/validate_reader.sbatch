#!/usr/bin/env bash
#SBATCH --job-name=equal-step-reader
#SBATCH --partition=gpu_ai
#SBATCH --nodelist=5500-node02
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:20:00
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/share/home/dengkn/SDPO_SVC
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec /share/home/dengkn/miniconda3/envs/sdpo/bin/python validate_reader.py
