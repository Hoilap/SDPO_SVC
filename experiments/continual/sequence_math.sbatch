#!/usr/bin/env bash
#SBATCH --job-name=sdpo-sequence-math
#SBATCH --partition=gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --mem=460000
#SBATCH --time=0
#SBATCH --output=logs/sdpo-sequence-math-%j.out
#SBATCH --error=logs/sdpo-sequence-math-%j.err
set -euo pipefail
ulimit -S -u 16384
ulimit -c 0
cd "${SLURM_SUBMIT_DIR:?}"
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
export TASK=math EXPERIMENT=sdpo-sequence-math
repository=/share/home/dengkn/SDPO_SVC
python -m experiments.continual.sdpo_reward_granularity \
  --arm sequence_js --stage math \
  --initial-model /share/home/dengkn/model/Qwen3-4B-Instruct-2507 \
  --train-files "$repository/datasets/cl/math/DAPO-Math-17k/data/dapo-math-17k.parquet" \
  --val-files "$repository/outputs/sdpo_cl_try/124450/eval_data/aime24.parquet" \
    "$repository/outputs/sdpo_cl_try/124450/eval_data/aime25.parquet" \
    "$repository/outputs/sdpo_cl_try/124450/eval_data/math500.parquet" \
  --output-root "$repository/outputs/reward_granularity/sequence_js/seed42/${SLURM_JOB_ID}" \
  --seed 42 --warmup 10 --steps 93 "$@"
