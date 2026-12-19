#!/usr/bin/env bash
#SBATCH --partition=gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail
ulimit -c 0
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH=/share/home/dengkn/SDPO_SVC/outputs/reward_granularity/full_math_579948_20261111/source
cd "$PYTHONPATH"
root=/share/home/dengkn/SDPO_SVC/outputs/reward_granularity/dense_js579948_svc_20261116
if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then
 python3 "$root/measure_weight_geometry.py" --manifest "$root/manifest.json" --output "$root/geometry" --rank 64 --device cpu
else
 python3 "$root/measure_delta_spectrum.py" --base /share/home/dengkn/model/Qwen3-4B-Instruct-2507 --trained "$root/hf_model" --output "$root/delta_spectrum.json" --device cpu
fi
