#!/usr/bin/env bash
#SBATCH --job-name=full-spectrum-summary
#SBATCH --partition=gpu_ai,gpu_chen
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/matplotlib_cache"
python_bin=/share/home/dengkn/miniconda3/envs/sdpo/bin/python
"$python_bin" measure_equal_step_full_spectrum.py manifest.json . --previous /share/home/dengkn/SDPO_SVC/outputs/equal_step_geometry_20261126
/share/home/dengkn/miniconda3/envs/memorymixture/bin/python plot_results.py
"$python_bin" verify_results.py
