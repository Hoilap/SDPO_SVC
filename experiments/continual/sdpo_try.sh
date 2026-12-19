#!/usr/bin/env bash
#SBATCH --job-name=sdpo-try
#SBATCH --nodes=1
#SBATCH --partition=gpu_chen
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --mem=460000
#SBATCH --cpus-per-task=24
#SBATCH --time=0
#SBATCH --output=logs/sdpo-try-%j.out
#SBATCH --error=logs/sdpo-try-%j.err
set -euo pipefail
ulimit -S -u 16384
echo "Max processes soft limit: $(ulimit -Su)"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
else
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(cd "$script_dir/../.." && pwd)"
fi
export PROJECT_ROOT RUN_PROFILE=try CONTINUAL_METHOD=sdpo
export TRAIN_SAMPLE_LIMIT=3000 TRAIN_SHUFFLE_OVERRIDE=false
export ASYNC_REWARD=true ASYNC_REWARD_WORKERS=2
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=2
export START_TASK=0 END_TASK=3
export CONFIG_NAME=sdpo TOTAL_EPOCHS=1 TOTAL_TRAINING_STEPS=null
export TRAIN_BATCH_SIZE=32
# 3000 samples / 32 per batch = 93 updates; ceil(93 * 0.35) = 33.
export TEST_FREQ="${VALID_FREQ:-33}"
export AGENT_LOOP_WORKERS=2 EVAL_AGENT_LOOP_WORKERS=2
exec bash "$PROJECT_ROOT/experiments/continual/run_sdpo_svc_cl.sh" "$@"
