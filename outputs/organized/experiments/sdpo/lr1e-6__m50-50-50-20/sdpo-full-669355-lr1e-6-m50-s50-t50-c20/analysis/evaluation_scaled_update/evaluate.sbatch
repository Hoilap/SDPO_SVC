#!/usr/bin/env bash
set -euo pipefail
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load gcc/9.1.0
export CC="$(command -v gcc)" CXX="$(command -v g++)"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1 VLLM_USE_V1=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=2
export HYDRA_FULL_ERROR=1 WANDB_MODE=offline
exec python3 "$1/evaluate.py" --scale "${2:-10}"
