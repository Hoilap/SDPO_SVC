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
python3 "$root/svc.py" --base-model /share/home/dengkn/model/Qwen3-4B-Instruct-2507 --previous-model /share/home/dengkn/model/Qwen3-4B-Instruct-2507 --raw-model /share/home/dengkn/SDPO_SVC/outputs/a_group_four_stage_w0/study-20261103/shared_math/hf_models/01-math-raw --output-dir "$root/hf_model" --rank 64 --alpha 1 --strength 0.5 --oversample 8 --niter 2 --seed 0 --device cpu
python3 "$root/verify.py"
