#!/bin/bash
#SBATCH --job-name=science10_ext_cos
#SBATCH --partition=x86_64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/share/home/dengkn/SDPO_SVC}
cd "$PROJECT_ROOT"
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd "$PROJECT_ROOT/outputs/organized/comparisons/science10/extended_direction_similarity_20261219"
python3 -u measure_extended.py
python3 combine_horizontal.py
