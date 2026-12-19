#!/usr/bin/env bash
#SBATCH --job-name=probe-675297-repeat
#SBATCH --partition=gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90000
#SBATCH --time=01:00:00
set -euo pipefail
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load gcc/9.1.0
export CC="$(command -v gcc)" CXX="$(command -v g++)"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1 VLLM_USE_V1=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export https_proxy=http://192.168.10.22:3128
python3 "$SLURM_SUBMIT_DIR/probe.py" --output "$SLURM_SUBMIT_DIR/results_$SLURM_JOB_ID"
