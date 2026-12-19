#!/usr/bin/env bash
#SBATCH --job-name=seq675297-top1-mean
#SBATCH --partition=x86_64
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --array=0-15
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err
set -euo pipefail
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec python3 measure_seq675297.py --part "$SLURM_ARRAY_TASK_ID"
