#!/usr/bin/env bash
#SBATCH --job-name=rlcsd-737688-math-cv
#SBATCH --partition=gpu_ai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:25:00

set -euo pipefail
threads=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python=/share/home/dengkn/miniconda3/envs/sdpo/bin/python3
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    exec "$python" math_cv.py --part "$SLURM_ARRAY_TASK_ID"
fi
exec /usr/bin/python3 math_cv.py
