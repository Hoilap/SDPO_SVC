#!/usr/bin/env bash
#SBATCH --job-name=equal-step-fullleft
#SBATCH --partition=gpu_ai,gpu_chen
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-159
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec /share/home/dengkn/miniconda3/envs/sdpo/bin/python measure_equal_step_full_left.py manifest.json . --spectra-root /share/home/dengkn/SDPO_SVC/outputs/equal_step_full_spectrum_20261126 --task "$SLURM_ARRAY_TASK_ID"
