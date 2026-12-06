#!/usr/bin/env bash
#SBATCH --job-name=rlcsd-cl-lr1e6
#SBATCH --nodes=1
#SBATCH --partition=gpu_chen
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --mem=460000
#SBATCH --time=0
#SBATCH --output=logs/rlcsd-cl-lr1e6-%j.out
#SBATCH --error=logs/rlcsd-cl-lr1e6-%j.err
set -euo pipefail
ulimit -S -u 16384

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
else
    PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
export PROJECT_ROOT RUN_PROFILE=full CONTINUAL_METHOD=rlcsd CONFIG_NAME=rlcsd
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/rlcsd_cl_lr1e6/${SLURM_JOB_ID:-preflight}}"
export BASE_MODEL="${BASE_MODEL:-$PROJECT_ROOT/../model/Qwen3-4B-Instruct-2507}"
export TOTAL_EPOCHS=1 TOTAL_TRAINING_STEPS=null LEARNING_RATE=1e-6 LR_WARMUP_STEPS=0 TRAIN_SAMPLE_LIMIT=3000
export TEST_FREQ=-1 ASYNC_REWARD=true ASYNC_REWARD_WORKERS=2 CODE_REWARD_MAX_CONCURRENCY=2
export TRAIN_BATCH_SIZE=32 PPO_MINI_BATCH_SIZE=32 PPO_MICRO_BATCH_SIZE_PER_GPU=1
export ROLLOUT_BATCH_SIZE=4 ROLLOUT_TENSOR_PARALLEL_SIZE=2
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=2 WANDB_MODE=offline
export AGENT_LOOP_WORKERS=2 EVAL_AGENT_LOOP_WORKERS=2
export SDPO_CONDA_ROOT="${SDPO_CONDA_ROOT:-/share/home/dengkn/miniconda3}"
export https_proxy="${https_proxy:-http://192.168.10.22:3128}"
if [[ -n "${SLURM_JOB_ID:-}" ]] && ! command -v module >/dev/null 2>&1; then
    source /etc/profile.d/modules.sh
fi
exec bash "$PROJECT_ROOT/experiments/continual/run_sdpo_svc_cl.sh" "$@"
