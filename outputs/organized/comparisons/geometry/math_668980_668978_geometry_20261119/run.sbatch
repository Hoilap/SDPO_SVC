#!/usr/bin/env bash
#SBATCH --job-name=math-668980-668978
#SBATCH --partition=x86_64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --time=01:00:00
#SBATCH --array=0-15
set -euo pipefail
repo=/share/home/dengkn/SDPO_SVC
root=$repo/outputs/math_668980_668978_geometry_20261119
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1
export PYTHONPATH=$repo/outputs/math_575705_geometry_20261117:$repo
cd "$repo"
python "$root/compute.py" "$SLURM_ARRAY_TASK_ID"
