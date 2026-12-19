#!/usr/bin/env bash
#SBATCH --job-name=a4-s50-svc-resume
#SBATCH --partition=gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=460000
#SBATCH --time=0
#SBATCH --output=/share/home/dengkn/SDPO_SVC/logs/a4-s50-svc-resume-%j.out
#SBATCH --error=/share/home/dengkn/SDPO_SVC/logs/a4-s50-svc-resume-%j.err
set -euo pipefail
ulimit -S -u 16384
ulimit -c 0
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
export TASK=evaluation EXPERIMENT=resume-589465-score-only
export A4_SOURCE_ROOT=/share/home/dengkn/SDPO_SVC/outputs/a_group_four_stage_w0/study-20261103/source
export PYTHONPATH="$A4_SOURCE_ROOT"
cd "$A4_SOURCE_ROOT"
exec python3 /share/home/dengkn/SDPO_SVC/outputs/a_group_science50/study-20261106/resume_science50_scores.py \
  --study /share/home/dengkn/SDPO_SVC/outputs/a_group_science50/study-20261106 \
  --root /share/home/dengkn/SDPO_SVC/outputs/a_group_science50/study-20261106/resume-589465-20261109
