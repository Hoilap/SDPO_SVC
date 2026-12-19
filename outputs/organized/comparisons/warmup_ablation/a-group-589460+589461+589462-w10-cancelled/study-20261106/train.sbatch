#!/usr/bin/env bash
#SBATCH --job-name=a4-w10
#SBATCH --partition=gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=460000
#SBATCH --time=0
#SBATCH --output=logs/a4-w10-%j.out
#SBATCH --error=logs/a4-w10-%j.err
set -euo pipefail
ulimit -S -u 16384
ulimit -c 0
: "${A4_W10_STUDY_ROOT:?Set A4_W10_STUDY_ROOT to the prepared isolated study}"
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
export PYTHONPATH="${A4_SOURCE_ROOT:?Set frozen source root}"
cd "$A4_SOURCE_ROOT"
exec python3 "$A4_W10_STUDY_ROOT/a_group_four_stage_w10.py" \
    --study-root "$A4_W10_STUDY_ROOT" --run "${1:?Specify shared_math, sdpo, or sdpo_svc}"
