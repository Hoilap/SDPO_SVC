#!/usr/bin/env bash
#SBATCH --job-name=668901-math-geometry
#SBATCH --partition=x86_64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:30:00
#SBATCH --array=10,20,30,40,50
set -euo pipefail
repo=/share/home/dengkn/SDPO_SVC
root=$repo/outputs/job_668901_checkpoint_geometry
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
export PYTHONPATH=$repo/outputs/math_575705_geometry_20261117:$repo
cd "$repo"
python "$root/compute.py" --step "$SLURM_ARRAY_TASK_ID" --threads "$SLURM_CPUS_PER_TASK"
