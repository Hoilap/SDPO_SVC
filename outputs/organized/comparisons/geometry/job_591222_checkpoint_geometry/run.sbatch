#!/usr/bin/env bash
#SBATCH --job-name=591222-step-geometry
#SBATCH --partition=gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --time=04:00:00
#SBATCH --array=0-3
set -euo pipefail
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export https_proxy=http://192.168.10.22:3128
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
export PYTHONPATH=/share/home/dengkn/SDPO_SVC
root=/share/home/dengkn/SDPO_SVC/outputs/job_591222_checkpoint_geometry
steps=(10 33 66 93)
cd /share/home/dengkn/SDPO_SVC
python "$root/compute.py" --root "$root" --step "${steps[$SLURM_ARRAY_TASK_ID]}"
