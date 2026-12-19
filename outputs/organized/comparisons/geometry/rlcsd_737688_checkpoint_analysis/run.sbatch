#!/usr/bin/env bash
#SBATCH --job-name=rlcsd-737688-analysis
#SBATCH --partition=x86_64,gpu_ai,gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:40:00

set -euo pipefail
repo=/share/home/dengkn/SDPO_SVC
threads=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo"
python=/share/home/dengkn/miniconda3/envs/sdpo/bin/python3
if [[ ${1:?analysis action required} == preflight || $1 == finalize ]]; then
    exec /usr/bin/python3 ./analyze.py "$1"
elif [[ $1 == worker ]]; then
    exec "$python" ./analyze.py worker --part "$SLURM_ARRAY_TASK_ID"
fi
