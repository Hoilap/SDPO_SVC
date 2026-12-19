#!/usr/bin/env bash
#SBATCH --job-name=grpo-sdpo-stage-spectrum
#SBATCH --partition=gpu_chen
#SBATCH --array=0-5%3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
set -euo pipefail
ulimit -c 0
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=/share/home/dengkn/SDPO_SVC/outputs/reward_granularity/full_math_579948_20261111/source
analysis_root=/share/home/dengkn/SDPO_SVC/outputs/reward_granularity/grpo122088_sdpo579948_stage_spectra
cd "$PYTHONPATH"
python3 "$analysis_root/run_analysis.py" --root "$analysis_root" --task "$SLURM_ARRAY_TASK_ID"
