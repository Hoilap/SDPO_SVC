#!/usr/bin/env bash
#SBATCH --job-name=seq-js-678254-directions
#SBATCH --partition=x86_64
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=0
#SBATCH --time=02:00:00
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec /share/home/dengkn/miniconda3/envs/sdpo/bin/python measure.py --train-job "$1"
