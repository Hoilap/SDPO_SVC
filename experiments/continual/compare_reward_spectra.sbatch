#!/usr/bin/env bash
#SBATCH --partition=gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128000
#SBATCH --time=0
set -euo pipefail

: "${SPECTRA_SOURCE_ROOT:?}"
: "${SPECTRA_OUTPUT_ROOT:?}"
: "${SPECTRA_BASE_MODEL:?}"
: "${SPECTRA_DENSE_MODEL:?}"
: "${SPECTRA_SEQUENCE_JSON:?}"

source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export PYTHONPATH="$SPECTRA_SOURCE_ROOT"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd "$SPECTRA_SOURCE_ROOT"

python -m experiments.continual.measure_delta_spectrum \
  --base "$SPECTRA_BASE_MODEL" \
  --trained "$SPECTRA_DENSE_MODEL" \
  --device cuda:0 \
  --output "$SPECTRA_OUTPUT_ROOT/dense_math.json"

python -m experiments.continual.compare_reward_spectra \
  --dense "$SPECTRA_OUTPUT_ROOT/dense_math.json" \
  --sequence "$SPECTRA_SEQUENCE_JSON" \
  --output-json "$SPECTRA_OUTPUT_ROOT/comparison.json" \
  --output-md "$SPECTRA_OUTPUT_ROOT/report.md"
