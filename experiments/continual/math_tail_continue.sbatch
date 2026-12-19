#!/usr/bin/env bash
#SBATCH --job-name=tail-continue
#SBATCH --partition=gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --mem=460000
#SBATCH --time=0
#SBATCH --output=logs/tail-continue-%A_%a.out
#SBATCH --error=logs/tail-continue-%A_%a.err
set -euo pipefail
ulimit -S -u 16384
ulimit -c 0
cd "${SLURM_SUBMIT_DIR:-/share/home/dengkn/SDPO_SVC}"
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load gcc/9.1.0
export CC="$(command -v gcc)" CXX="$(command -v g++)"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export https_proxy=http://192.168.10.22:3128
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 VLLM_USE_V1=1 TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CODE_REWARD_MAX_CONCURRENCY=2 HYDRA_FULL_ERROR=1 WANDB_MODE=offline
# Keep every SVD event; Ray's default deduplication can hide equal-shaped layers.
export RAY_DEDUP_LOGS=0
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    case "$SLURM_ARRAY_TASK_ID" in
        0) reference=/share/home/dengkn/SDPO_SVC/outputs/math_tail_update/gamma1.1-r32-seed42/588758 ;;
        1) reference=/share/home/dengkn/SDPO_SVC/outputs/math_tail_update/gamma1.25-r32-seed42/588596 ;;
        *) echo "Expected array index 0 or 1" >&2; exit 2 ;;
    esac
    python3 -m experiments.continual.math_tail_continue --reference-root "$reference" "$@"
else
    python3 -m experiments.continual.math_tail_continue "$@"
fi
