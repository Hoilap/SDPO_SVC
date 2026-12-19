#!/usr/bin/env bash
#SBATCH --job-name=base-tail99
#SBATCH --partition=gpu_ai,gpu_chen
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --array=0-15
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/share/home/dengkn/SDPO_SVC
exec /share/home/dengkn/miniconda3/envs/sdpo/bin/python measure_base_tail_energy.py manifest.json . --part "$SLURM_ARRAY_TASK_ID" --parts 16 --threads 1
