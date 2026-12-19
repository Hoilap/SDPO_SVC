"""Train only Science10, then evaluate the complete Math and Science tests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path('/share/home/dengkn/SDPO_SVC')
ROOT = REPO / 'outputs/science10_alignment_rerun_20261129'
OUT = REPO / 'outputs'
EVALUATION_NAME = 'science-step10'
sys.path.insert(0, str(OUT / 'align_evaluation'))
from align_evaluate import evaluate

GRPO_PARENT = OUT / 'grpo_math50_ref589465_592879/study-20261115-lr1e6-relaunch668488'
SDPO = OUT / 'sdpo_full/study-20261117-lr1e6-m50-s50-t50-c20'
SST = OUT / 'sdpo_sst_refresh10/study-20261119-m50-s50'
TWO = OUT / 'two_sdpo_experiments/study-20261116-m10s10-m50s50'
ARMS = {
    'grpo_lr1e6': (OUT / 'grpo_tail668499/study-20261115-s50-t50-c20', GRPO_PARENT / 'source', 'science_train_command.json'),
    'sdpo_lr1e6': (SDPO, SDPO / 'source', 'science_train_command.json'),
    'sst_lr1e5': (SST, SST / 'source', 'science_train_command.json'),
    'sdpo_lr1e5': (TWO / 'm50-s50', TWO / 'source', 'science_command.json'),
}


def read(p):
    return json.loads(p.read_text())


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2) + '\n')


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def check_weights(p):
    index = p / 'model.safetensors.index.json'
    names = set(read(index)['weight_map'].values()) if index.exists() else {x.name for x in p.glob('*.safetensors')}
    assert (p / 'config.json').is_file() and names, p
    for name in names:
        assert (p / name).stat().st_size > 0, p / name


def env(source):
    return dict(os.environ, PYTHONPATH=str(source), TASK='science', EXPERIMENT='science-alignment-preflight')


def prepare(arm):
    import pyarrow.parquet as pq
    import yaml
    old, frozen, filename = ARMS[arm]
    dest = ROOT / arm
    assert not (dest / 'started.json').exists(), dest
    assert not (dest / 'preflight_passed.json').exists(), dest
    original = read(old / 'audit' / filename)
    assert original[1] == '-m' and original[3:5] == ['--config-name', 'sdpo']
    oldargs = {s.split('=', 1)[0].lstrip('+'): s.split('=', 1)[1] for s in original[5:]}
    check_weights(Path(oldargs['actor_rollout_ref.model.path']))
    dest.mkdir(exist_ok=True)
    source = dest / 'source'
    if not source.exists():
        shutil.copytree(frozen, source, ignore=shutil.ignore_patterns('.git', '__pycache__', '*.pyc', 'wandb', '.runtime'))
    frozen_hashes = {str(p.relative_to(frozen)): sha(p) for p in frozen.rglob('*.py') if '__pycache__' not in str(p)}
    assert all(sha(source / name) == digest for name, digest in frozen_hashes.items())
    write(dest / 'source_snapshot.json', {'source': str(frozen), 'python_sha256': frozen_hashes})
    updates = {
        'trainer.default_local_dir': str(dest / 'checkpoints/science'),
        'trainer.save_freq': '10',
        'trainer.max_actor_ckpt_to_keep': '1',
        'trainer.resume_mode': 'disable',
        'trainer.total_training_steps': '10',
        'trainer.group_name': 'science10-alignment-20261129',
        'trainer.experiment_name': arm + '-science10',
        'actor_rollout_ref.actor.checkpoint.save_contents': "['model','extra']",
    }
    if 'trainer.warmup_checkpoint_steps' in oldargs:
        updates['trainer.warmup_checkpoint_steps'] = '[10]'
    command = [sys.executable, *original[1:5]]
    for s in original[5:]:
        key = s.split('=', 1)[0].lstrip('+')
        if key == 'trainer.final_hf_model_dir':
            continue
        if key in updates:
            command.append(s.split('=', 1)[0] + '=' + updates.pop(key))
        else:
            command.append(s)
    command.extend(k + '=' + v for k, v in updates.items())
    # Rewrite source-bound paths only; preserve model and data paths exactly.
    command = [s.replace(str(frozen) + '/', str(source) + '/') for s in command]
    write(dest / 'original_command.json', original)
    write(dest / 'train_command.json', command)
    proc = subprocess.run(command + ['--cfg', 'job', '--resolve'], cwd=source, env=env(source), text=True, capture_output=True)
    (dest / 'config.stderr').write_text(proc.stderr)
    assert proc.returncode == 0, proc.stderr[-4000:]
    (dest / 'config.yaml').write_text(proc.stdout)
    config = yaml.safe_load(proc.stdout)
    assert config['trainer']['total_training_steps'] == 10
    assert config['trainer']['save_freq'] == 10 and config['trainer']['max_actor_ckpt_to_keep'] == 1
    assert config['actor_rollout_ref']['model']['path'] == oldargs['actor_rollout_ref.model.path']
    files = config['data']['train_files']
    val_files = config['data']['val_files']
    train_rows = sum(pq.read_metadata(f).num_rows for f in files)
    questions = sum(pq.read_metadata(f).num_rows for f in val_files)
    assert train_rows >= 3000 and questions > 0
    plan = dict(arm=arm, original_study=str(old), frozen_source=str(frozen), source=str(source),
                initial_model=oldargs['actor_rollout_ref.model.path'], train_rows=train_rows,
                test_questions=questions, saves=[10], training_config=config,
                command_sha256=sha(dest / 'train_command.json'))
    evaluate(dest, plan, EVALUATION_NAME, check_only=True)
    write(dest / 'preflight_passed.json', plan)
    print('PREFLIGHT PASSED', arm, 'train_rows', train_rows, 'test_questions', questions, flush=True)


def run(arm):
    dest = ROOT / arm
    plan = read(dest / 'preflight_passed.json')
    assert sha(dest / 'train_command.json') == plan['command_sha256']
    assert os.environ.get('SLURM_JOB_ID')
    source = dest / 'source'
    snapshot = read(dest / 'source_snapshot.json')['python_sha256']
    assert all(sha(source / name) == digest for name, digest in snapshot.items())
    check_weights(Path(plan['initial_model']))
    evaluate(dest, plan, EVALUATION_NAME, check_only=True)
    with (dest / 'started.json').open('x') as f:
        json.dump({'job_id': os.environ['SLURM_JOB_ID']}, f)
    os.environ.update(PYTHONPATH=str(source), TASK='science', EXPERIMENT=arm + '-science10', WANDB_DIR=str(dest))
    print('PREFLIGHT PASSED; START TRAIN', arm, 'Science10 only; save step10 then full test', flush=True)
    subprocess.run(read(dest / 'train_command.json'), cwd=source, check=True)
    for step in plan['saves']:
        shards = list((dest / f'checkpoints/science/global_step_{step}/actor').glob('model_world_size_4_rank_*.pt'))
        assert len(shards) == 4 and all(p.stat().st_size > 0 for p in shards), (step, shards)
    model = dest / 'hf_models/science-step10-raw'
    subprocess.run([sys.executable, '-m', 'verl.model_merger', 'merge', '--backend', 'fsdp',
                    '--local_dir', str(dest / 'checkpoints/science/global_step_10/actor'),
                    '--target_dir', str(model)], cwd=source, check=True)
    check_weights(model)
    write(dest / 'training_complete.json', {'model': str(model), 'saves': plan['saves']})
    evaluate(dest, plan, EVALUATION_NAME)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--evaluate-only', action='store_true')
    mode.add_argument('--check-evaluation', action='store_true')
    parser.add_argument('--arm', choices=ARMS, required=True)
    args = parser.parse_args()
    if args.evaluate_only or args.check_evaluation:
        dest = ROOT / args.arm
        evaluate(dest, read(dest / 'preflight_passed.json'), EVALUATION_NAME, check_only=args.check_evaluation)
    elif args.prepare:
        prepare(args.arm)
    else:
        run(args.arm)
