#!/bin/bash
#SBATCH --job-name=science10_rlcsd
#SBATCH --partition=x86_64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd /share/home/dengkn/SDPO_SVC/outputs/organized/comparisons/science10/extended_direction_similarity_20261219
python3 -u -c 'import measure_extended as m; m.ROOT = m.ROOT / "rlcsd"; m.main()'
