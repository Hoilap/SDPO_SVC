#!/usr/bin/env bash
#SBATCH --job-name=sdpo668478-spectrum
#SBATCH --partition=gpu_chen
#SBATCH --array=0-1%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail
ulimit -c 0
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=""
: "${ANALYSIS_668478_ROOT:?}"
export PYTHONPATH=/share/home/dengkn/SDPO_SVC/outputs/reward_granularity/math_abs_advantage_w0_20261114/source
cd "$PYTHONPATH"
analysis_root="$ANALYSIS_668478_ROOT"
if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then
  python3 "$analysis_root/measure_weight_geometry.py" \
    --manifest "$analysis_root/manifest.json" --output "$analysis_root/geometry" --rank 64 --device cpu
else
  python3 "$analysis_root/measure_delta_spectrum.py" \
    --base /share/home/dengkn/model/Qwen3-4B-Instruct-2507 \
    --trained /share/home/dengkn/SDPO_SVC/outputs/reward_granularity/math_abs_advantage_w0_20261114/run_668478/hf_models/step_50 \
    --output "$analysis_root/delta_spectrum.json" --device cpu
fi
