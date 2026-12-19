#!/usr/bin/env bash
#SBATCH --job-name=math-674031-geometry
#SBATCH --partition=x86_64,gpu_ai,gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=00:40:00
#SBATCH --array=0-15
set -euo pipefail
repo=/share/home/dengkn/SDPO_SVC
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo/outputs/math_575705_geometry_20261117:$repo"
exec python ./compute.py "$SLURM_ARRAY_TASK_ID" --workers 1 --threads 4
