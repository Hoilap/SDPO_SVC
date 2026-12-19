#!/usr/bin/env bash
#SBATCH --job-name=grpo122088-math-spectrum
#SBATCH --partition=gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -euo pipefail
ulimit -c 0
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONPATH=/share/home/dengkn/SDPO_SVC/outputs/reward_granularity/full_math_579948_20261111/source
cd "$PYTHONPATH"
python3 -m experiments.continual.measure_delta_spectrum \
  --base /share/home/dengkn/model/Qwen3-4B-Instruct-2507 \
  --trained /share/home/dengkn/SDPO_SVC/outputs/grpo_cl_try/122088/hf_models/01-math-raw \
  --device cuda:0 \
  --output /share/home/dengkn/SDPO_SVC/outputs/reward_granularity/grpo_122088_math_spectrum/grpo_math.json
