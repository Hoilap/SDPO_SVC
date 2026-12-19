#!/usr/bin/env bash
#SBATCH --job-name=science-SDPO-Gtail
#SBATCH --partition=gpu_chen
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --mem=460000
#SBATCH --time=0
#SBATCH --output=logs/science-SDPO-Gtail-%j.out
#SBATCH --error=logs/science-SDPO-Gtail-%j.err

# Submit from the repository root. Reuse the existing Math transplant and its
# evaluation; train Science once, then fully evaluate only Math and Science.
# bash experiments/causal/science_sdpo_grpo_tail.sbatch --preflight-only
# sbatch experiments/causal/science_sdpo_grpo_tail.sbatch
set -euo pipefail
ulimit -S -u 16384
echo "Max processes soft limit: $(ulimit -Su)"
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-/share/home/dengkn/SDPO_SVC}}"
cd "$PROJECT_ROOT"
source "${SDPO_CONDA_ROOT:-/share/home/dengkn/miniconda3}/etc/profile.d/conda.sh"
conda activate sdpo
if ! command -v module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load gcc/9.1.0
export CC="$(command -v gcc)" CXX="$(command -v g++)"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export https_proxy=http://192.168.10.22:3128
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 VLLM_USE_V1=1 TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HYDRA_FULL_ERROR=1
# Keep metrics locally so W&B network failures cannot abort training.
# Set WANDB_MODE=online explicitly to enable live uploads.
export WANDB_PROJECT="${WANDB_PROJECT:-SDPO}" WANDB_MODE="${WANDB_MODE:-offline}"
export TASK=science EXPERIMENT=tail-seed1-SDPO-principal-GRPO-tail-Science
export SOURCE_ROOT="${SOURCE_ROOT:-$PROJECT_ROOT/outputs/causal_tail_seed1/118343}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/causal_tail_transplant/${SLURM_JOB_ID:-manual}}"

python3 - "$@" <<'PY'
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pyarrow.parquet as pq

parser = argparse.ArgumentParser()
parser.add_argument('--preflight-only', action='store_true')
args = parser.parse_args()
project = Path(os.environ['PROJECT_ROOT']).resolve()
source = Path(os.environ['SOURCE_ROOT']).resolve()
output = Path(os.environ['OUTPUT_ROOT']).resolve()
arm = 'SDPO-principal+GRPO-tail'
name = os.environ['EXPERIMENT']
data_path = source / 'data/dataset_manifest.json'
tail_path = source / 'tail_arms/manifest.json'
data = json.loads(data_path.read_text())
tails = json.loads(tail_path.read_text())
model = Path(tails['arms'][arm]).resolve()
baseline = source / 'evaluation/after_math' / arm / '0.metrics.json'
before = json.loads(baseline.read_text())
if before.get('step') != 0 or before.get('num_samples', 0) <= 0 or not before.get('metrics'):
    raise ValueError(f'Incomplete existing ckpt1 evaluation: {baseline}')
if not (model / 'config.json').is_file() or not list(model.glob('*.safetensors')):
    raise FileNotFoundError(f'Incomplete transplant model: {model}')
train_files = data['science_train']
eval_files = []
for key in ['aime24', 'aime25', 'math500', 'sciknoweval', 'gpqa']:
    files = data['evaluation'][key]
    eval_files.extend(files if isinstance(files, list) else [files])
from data.preflight_rl_dataset import validate_group
validate_group('transplant Science train', [Path(p) for p in train_files])
validate_group('transplant Math + Science evaluation', [Path(p) for p in eval_files])
counts = Counter()
for file in eval_files:
    counts.update(pq.read_table(file, columns=['data_source'])['data_source'].to_pylist())
print('PREFLIGHT ' + json.dumps(dict(arm=arm, model=str(model),
      reused_ckpt1_metrics=str(baseline), train_sample_limit=3000, seed=42,
      evaluation_questions_by_source=dict(counts), evaluation_responses_per_question=8)), flush=True)
checkpoint = output / 'checkpoints' / name
hf = output / 'science_hf' / arm
scorer = project / 'verl/utils/reward_score/feedback/__init__.py'
train = [sys.executable, '-m', 'verl.trainer.main_ppo', '--config-name', 'sdpo',
    'ray_kwargs.ray_init.num_cpus=24',
    'data.train_files=' + json.dumps(train_files), 'data.val_files=' + json.dumps(eval_files),
    'data.train_max_samples=3000', 'data.train_batch_size=32', 'data.shuffle=True', 'data.seed=42',
    'data.training_val_fraction=0.1', 'data.training_val_seed=42', 'data.val_max_samples=-1',
    'data.val_batch_size=8',
    'actor_rollout_ref.model.path=' + str(model),
    'actor_rollout_ref.actor.data_loader_seed=42', 'actor_rollout_ref.actor.fsdp_config.seed=42',
    'actor_rollout_ref.ref.fsdp_config.seed=42', 'actor_rollout_ref.actor.optim.lr=1e-5',
    'actor_rollout_ref.actor.ppo_mini_batch_size=32',
    'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1',
    'actor_rollout_ref.rollout.n=4', 'actor_rollout_ref.rollout.tensor_model_parallel_size=2',
    'actor_rollout_ref.rollout.agent.num_workers=8', 'actor_rollout_ref.rollout.val_kwargs.n=8',
    'algorithm.rollout_correction.rollout_is=token',
    'actor_rollout_ref.actor.self_distillation.teacher_path=' + str(model),
    'actor_rollout_ref.actor.self_distillation.teacher_init_alpha=1.0',
    'trainer.project_name=' + os.environ['WANDB_PROJECT'], 'trainer.group_name=tail-causal-seed1',
    'trainer.experiment_name=' + name, "trainer.logger=['console','wandb']",
    'trainer.default_local_dir=' + str(checkpoint), 'trainer.resume_mode=disable',
    'trainer.total_epochs=1', 'trainer.val_before_train=False', 'trainer.test_freq=23',
    '+trainer.test_skip_last_interval=True',
    'trainer.validation_data_dir=' + str(output / 'evaluation/valid/during_science' / name),
    'trainer.validation_dump_generations=False', 'trainer.save_freq=-1', '+trainer.final_hf_model_dir=' + str(hf),
    'trainer.max_actor_ckpt_to_keep=1', 'trainer.n_gpus_per_node=4', 'trainer.nnodes=1',
    "actor_rollout_ref.actor.checkpoint.save_contents=['hf_model']",
    'actor_rollout_ref.actor.checkpoint.async_save=False',
    "actor_rollout_ref.actor.checkpoint.load_contents=['model','extra']",
    'custom_reward_function.path=' + str(scorer)]
evaluate = [sys.executable, str(project / 'experiments/continual/evaluate_stage.py'),
    '--model', str(hf), '--name', name,
    '--output-root', str(output / 'evaluation/test/after_science'),
    '--agent-loop-workers', '2', '--scorer', str(scorer), '--dump-generations',
    '--val-files', *eval_files]
print('TRAIN COMMAND ' + shlex.join(train), flush=True)
print('FINAL EVAL COMMAND ' + shlex.join(evaluate), flush=True)
if args.preflight_only:
    # Compose the actual Hydra job without allocating a model or starting Ray.
    subprocess.run([*train, '--cfg', 'job'], check=True, stdout=subprocess.DEVNULL)
    print('PREFLIGHT COMPLETE: data, model and Hydra overrides verified; no ckpt1 evaluation', flush=True)
    sys.exit(0)
if not os.environ.get('SLURM_JOB_ID'):
    raise RuntimeError('Submit with sbatch; use --preflight-only for login-node checks')
output.mkdir(parents=True, exist_ok=False)
os.environ['WANDB_DIR'] = str(output / 'wandb')
Path(os.environ['WANDB_DIR']).mkdir()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

script = project / 'experiments/causal/science_sdpo_grpo_tail.sbatch'
provenance = dict(arm=arm, model=str(model), source_root=str(source),
    reused_ckpt1_metrics=str(baseline), ckpt1_metrics_sha256=digest(baseline),
    job_id=os.environ['SLURM_JOB_ID'], wandb_mode=os.environ['WANDB_MODE'],
    repository_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    source_sha256={str(p.relative_to(project)): digest(p) for p in [script, scorer,
        project / 'experiments/continual/evaluate_stage.py',
        project / 'verl/trainer/ppo/ray_trainer.py', project / 'verl/trainer/config/sdpo.yaml',
        project / 'verl/trainer/config/user.yaml']},
    questions_by_source=dict(counts), train_command=train, final_evaluation_command=evaluate)
(output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
shutil.copy2(script, output / script.name)
shutil.copy2(data_path, output / 'dataset_manifest.json')
shutil.copy2(tail_path, output / 'tail_manifest.json')
subprocess.run(train, check=True)
subprocess.run(evaluate, check=True)
print('COMPLETE: SDPO Science continuation and full Math + Science test', flush=True)
PY
