#!/usr/bin/env bash
#SBATCH --job-name=opsd-rkl-full-math
#SBATCH --partition=gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=460000
#SBATCH --time=0
set -euo pipefail
ulimit -S -u 16384
ulimit -c 0
: "${OPSD_SOURCE:?}"
: "${OPSD_REFERENCE:?}"
: "${OPSD_OUTPUT:?}"
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load gcc/9.1.0
export CC="$(command -v gcc)" CXX="$(command -v g++)"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export https_proxy=http://192.168.10.22:3128
export PYTHONUNBUFFERED=1 VLLM_USE_V1=1 TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export HYDRA_FULL_ERROR=1 WANDB_MODE=offline RAY_DEDUP_LOGS=0
export PYTHONPATH="$OPSD_SOURCE"
export TASK=math EXPERIMENT=opsd-rkl-math-w0-seed42-n1
cd "$OPSD_SOURCE"
exec python3 -m experiments.continual.opsd_math \
    --reference "$OPSD_REFERENCE" --source "$OPSD_SOURCE" --output "$OPSD_OUTPUT"
