#!/usr/bin/env bash
#SBATCH --job-name=grpo668025-svd
#SBATCH --partition=gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000
#SBATCH --time=04:00:00
set -euo pipefail
: "${CHECKPOINT_SVD_ROOT:?}"
: "${CHECKPOINT_SVD_SOURCE:?}"
: "${CHECKPOINT_SVD_BASE:?}"
: "${CHECKPOINT_SVD_MODEL:?}"
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export https_proxy=http://192.168.10.22:3128
export PYTHONPATH="$CHECKPOINT_SVD_SOURCE"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd "$CHECKPOINT_SVD_SOURCE"
python "$CHECKPOINT_SVD_ROOT/measure_delta_spectrum.py" \
    --base "$CHECKPOINT_SVD_BASE" --trained "$CHECKPOINT_SVD_MODEL" \
    --device cuda:0 --output "$CHECKPOINT_SVD_ROOT/delta_spectrum.json"
python "$CHECKPOINT_SVD_ROOT/analyze_opsd_spectra.py" \
    --spectrum "GRPO668025=$CHECKPOINT_SVD_ROOT/delta_spectrum.json" \
    --output "$CHECKPOINT_SVD_ROOT/components"
python "$CHECKPOINT_SVD_ROOT/measure_weight_geometry.py" \
    --manifest "$CHECKPOINT_SVD_ROOT/components/component_analysis.json" \
    --output "$CHECKPOINT_SVD_ROOT/weight_geometry" --rank 64 --device cuda:0
python "$CHECKPOINT_SVD_ROOT/summarize_checkpoint_svd.py" --analysis "$CHECKPOINT_SVD_ROOT"
