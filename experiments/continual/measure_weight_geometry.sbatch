#!/usr/bin/env bash
#SBATCH --job-name=weight-geometry-r64
#SBATCH --partition=gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --time=04:00:00
set -euo pipefail
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export PYTHONPATH=/share/home/dengkn/SDPO_SVC/outputs/opsd_math/study-20261113/source
root=/share/home/dengkn/SDPO_SVC/outputs/opsd_math/study-20261113
python "$root/measure_weight_geometry.py" \
    --manifest "$root/run/analysis/component_analysis.json" \
    --output "$root/weight_geometry_r64" --rank 64 --device cuda:0
