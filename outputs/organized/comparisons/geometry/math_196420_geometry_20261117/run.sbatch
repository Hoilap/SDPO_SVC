#!/usr/bin/env bash
#SBATCH --job-name=math196420-cpu
#SBATCH --partition=x86_64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=2-00:00:00
set -euo pipefail
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
export https_proxy=http://192.168.10.22:3128
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 PYTHONUNBUFFERED=1
export PYTHONPATH=/share/home/dengkn/SDPO_SVC
root=/share/home/dengkn/SDPO_SVC/outputs/math_196420_geometry_20261117
cd /share/home/dengkn/SDPO_SVC
python /share/home/dengkn/SDPO_SVC/outputs/math_575705_geometry_20261117/compute.py --root "$root/cpu" --trained /share/home/dengkn/SDPO_SVC/outputs/math_warmup_ab/math-w10-seed42/196420/hf_models/01-math --base-cache /share/home/dengkn/SDPO_SVC/outputs/weight_geometry_cache/Qwen3-4B-Instruct-2507-r64-fp64 --device cpu --threads 16
