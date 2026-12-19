#!/usr/bin/env bash
#SBATCH --job-name=sdpo-cl-w0
#SBATCH --nodes=1
#SBATCH --partition=gpu_chen
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --mem=460000
#SBATCH --cpus-per-task=24
#SBATCH --time=0
#SBATCH --output=logs/sdpo-cl-w0-%j.out
#SBATCH --error=logs/sdpo-cl-w0-%j.err
set -euo pipefail
ulimit -S -u 16384
ulimit -c 0
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load gcc/9.1.0
export https_proxy=http://192.168.10.22:3128
export PYTHONUNBUFFERED=1
: "${SDPO_STUDY_ROOT:?Set SDPO_STUDY_ROOT to the prepared study directory}"
exec python3 "$SDPO_STUDY_ROOT/source/experiments/continual/sdpo_warmup_study.py" \
    --run --study-root "$SDPO_STUDY_ROOT"
