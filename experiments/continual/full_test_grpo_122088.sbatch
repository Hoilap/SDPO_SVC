#!/usr/bin/env bash
#SBATCH --job-name=grpo-122088-fulltest
#SBATCH --nodes=1
#SBATCH --partition=gpu_chen
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --mem=460000
#SBATCH --cpus-per-task=24
#SBATCH --time=0
#SBATCH --output=logs/grpo-122088-fulltest-%j.out
#SBATCH --error=logs/grpo-122088-fulltest-%j.err
set -euo pipefail
ulimit -S -u 16384
echo "Max processes soft limit: $(ulimit -Su)"
source /share/home/dengkn/miniconda3/etc/profile.d/conda.sh
conda activate sdpo
cd /share/home/dengkn/SDPO_SVC
if ! command -v module >/dev/null 2>&1; then
    source /etc/profile.d/modules.sh
fi
module load gcc/9.1.0
export CC="$(command -v gcc)"
export CXX="$(command -v g++)"
"$CC" --version | head -n 1
compiler_check_dir=$(mktemp -d)
trap 'rm -rf "$compiler_check_dir"' EXIT
printf '#include <stdatomic.h>\nint main(void) { atomic_int x = 0; return atomic_load(&x); }\n' > "$compiler_check_dir/check.c"
"$CC" -std=c11 "$compiler_check_dir/check.c" -o "$compiler_check_dir/check"
"$compiler_check_dir/check"
# Slurm may export AMD visibility variables on this CUDA allocation.
# Preserve CUDA_VISIBLE_DEVICES so Ray uses the allocated NVIDIA GPUs.
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export VLLM_USE_V1=1
export TASK=evaluation EXPERIMENT=grpo-122088-fulltest
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CODE_REWARD_MAX_CONCURRENCY=2
export HYDRA_FULL_ERROR=1
python3 experiments/continual/full_test_grpo_122088.py \
    --manifest "${FULL_TEST_MANIFEST:-.runtime/grpo-122088-fulltest-manifest.json}" \
    --output-root "outputs/grpo_cl_try/122088/full_test/${SLURM_JOB_ID:?}"
