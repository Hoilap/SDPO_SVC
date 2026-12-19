#!/usr/bin/env bash
#SBATCH --job-name=grpo-math50-ref589465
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
: "${GRPO_MATH50_STUDY:?Set isolated study root}"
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
export CODE_REWARD_MAX_CONCURRENCY=2 HYDRA_FULL_ERROR=1 WANDB_MODE=offline
export TASK=math EXPERIMENT=grpo-math50-w0-seed42
export PYTHONPATH="$GRPO_MATH50_STUDY/source"
cd "$GRPO_MATH50_STUDY/source"
exec python3 "$GRPO_MATH50_STUDY/grpo_math50_reference.py" \
    --reference /share/home/dengkn/SDPO_SVC/outputs/a_group_science50/study-20261106 \
    --study-root "$GRPO_MATH50_STUDY"
