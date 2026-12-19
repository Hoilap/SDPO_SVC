#!/usr/bin/env bash
#SBATCH --job-name=sdpo-svc-code-test
#SBATCH --nodes=1
#SBATCH --partition=gpu_chen
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --mem=460000
#SBATCH --cpus-per-task=24
#SBATCH --time=0
#SBATCH --output=logs/sdpo-svc-code-fulltest-%j.out
#SBATCH --error=logs/sdpo-svc-code-fulltest-%j.err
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
export CC="$(command -v gcc)" CXX="$(command -v g++)"
compiler_check_dir=$(mktemp -d)
trap 'rm -rf "$compiler_check_dir"' EXIT
printf '#include <stdatomic.h>\nint main(void) { atomic_int x = 0; return atomic_load(&x); }\n' > "$compiler_check_dir/check.c"
"$CC" -std=c11 "$compiler_check_dir/check.c" -o "$compiler_check_dir/check"
"$compiler_check_dir/check"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export VLLM_USE_V1=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CODE_REWARD_MAX_CONCURRENCY=2 HYDRA_FULL_ERROR=1
python3 - <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

# Reuse the GRPO Code test files for a directly comparable full evaluation.
manifest = json.loads(Path('.runtime/grpo-122088-fulltest-manifest.json').read_text())
stage = next(s for s in manifest['stages'] if s['name'] == '04-code')
command = [sys.executable, 'experiments/continual/evaluate_stage.py',
           '--model', 'outputs/sdpo_svc_cl_try/123297/hf_models/04-code-svc',
           '--name', '04-code-svc',
           '--output-root', 'outputs/sdpo_svc_cl_try/123297/full_test/' + os.environ['SLURM_JOB_ID'],
           '--val-files', *stage['val_files']]
subprocess.run(command, check=True)
PY
