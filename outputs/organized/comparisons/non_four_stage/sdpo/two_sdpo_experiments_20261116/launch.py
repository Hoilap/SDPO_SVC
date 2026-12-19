"""Two independent standard SDPO curricula, with final HF exports only."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

ARMS = {'m10-s10': 10, 'm50-s50': 50}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_weights(model):
    assert (model / 'config.json').is_file(), model
    index = model / 'model.safetensors.index.json'
    names = set(read(index)['weight_map'].values()) if index.exists() else {p.name for p in model.glob('*.safetensors')}
    assert names, model
    for name in names:
        path = model / name
        with path.open('rb') as stream:
            length = struct.unpack('<Q', stream.read(8))[0]
            assert 0 < length < 100_000_000, path
            header = json.loads(stream.read(length))
        offsets = sorted(v['data_offsets'] for k, v in header.items() if k != '__metadata__')
        assert offsets and offsets[0][0] == 0
        assert all(a[1] == b[0] for a, b in zip(offsets, offsets[1:]))
        assert offsets[-1][1] + 8 + length == path.stat().st_size, path


def patch_final_export(source, method):
    path = source / 'verl/trainer/ppo/ray_trainer.py'
    original = path.read_text()
    updated = original
    if 'def _save_final_hf_model(' not in updated:
        anchor = '    def _save_checkpoint(self):'
        assert updated.count(anchor) == 1
        updated = updated.replace(anchor, method + anchor)
        anchor = '                # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.'
        assert updated.count(anchor) == 1
        call = ('                if is_last_step and self.config.trainer.get("final_hf_model_dir"):\n'
                '                    with marked_timer("export_final_hf_model", timing_raw, color="green"):\n'
                '                        self._save_final_hf_model()\n\n')
        updated = updated.replace(anchor, call + anchor)
    assert updated.count('def _save_final_hf_model(') == 1
    assert updated.count('self._save_final_hf_model()') == 1
    ast.parse(updated)
    path.write_text(updated)
    return dict(file=str(path.relative_to(source)), before_sha256=hashlib.sha256(original.encode()).hexdigest(), after_sha256=digest(path))


def prepare(root, reference):
    assert not (root / 'source').exists(), 'Already prepared; do not overwrite source snapshot'
    expected = read(reference / 'source_snapshot.json')['source_sha256']
    for name, checksum in expected.items():
        assert digest(reference / 'source' / name) == checksum, name
    shutil.copytree(reference / 'source', root / 'source', ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
    patch = patch_final_export(root / 'source', (root / 'final_export_method.txt').read_text())
    write(root / 'source_patch.json', patch)
    for name in ['reference_study.json', 'reference_train_command.json']:
        shutil.copyfile(reference / name, root / name)
    hashes = {str(p.relative_to(root / 'source')): digest(p) for p in sorted((root / 'source').rglob('*'))
              if p.is_file() and p.suffix != '.pyc' and '__pycache__' not in p.parts}
    write(root / 'source_snapshot.json', dict(copied_from=str(reference / 'source'), source_sha256=hashes))
    print('PREPARED: standard SDPO snapshot; isolated final-HF export addition only', flush=True)


def command(root, arm, stage, model):
    manifest = read(root / 'reference_study.json')
    baseline = read(root / 'reference_train_command.json')
    assert baseline[1:5] == ['-m', 'experiments.continual.warmup_ab_train', '--config-name', 'sdpo']
    settings = {k: v for k, v in (x.split('=', 1) for x in baseline[5:]) if 'warmup_checkpoint_steps' not in k}
    output = root / arm
    number = 1 if stage == 'math' else 2
    settings.update({
        'data.train_files': json.dumps(manifest['train'][stage]),
        'data.val_files': json.dumps(manifest['validation'][stage]),
        'data.train_batch_size': '32', 'data.train_max_samples': '3000',
        'data.max_prompt_length': '2048', 'data.max_response_length': '2048',
        'data.seed': '42', 'data.shuffle': str(stage == 'science'),
        'actor_rollout_ref.model.path': str(model), 'actor_rollout_ref.model.lora_rank': '0',
        'actor_rollout_ref.model.enable_gradient_checkpointing': 'True',
        'actor_rollout_ref.actor.policy_loss.loss_mode': 'sdpo',
        'actor_rollout_ref.actor.optim.lr': '1e-5', 'actor_rollout_ref.actor.optim.lr_warmup_steps': '0',
        'actor_rollout_ref.actor.self_distillation.teacher_path': str(model),
        'actor_rollout_ref.rollout.n': '4', '++actor_rollout_ref.rollout.engine_kwargs.vllm.seed': '0',
        'actor_rollout_ref.actor.checkpoint.save_contents': "['hf_model']",
        'actor_rollout_ref.actor.checkpoint.async_save': 'False',
        'trainer.total_training_steps': str(ARMS[arm]), 'trainer.total_epochs': '1',
        'trainer.save_freq': '-1', 'trainer.resume_mode': 'disable',
        'trainer.test_freq': '-1', 'trainer.val_before_train': 'False',
        'trainer.default_local_dir': str(output / 'unused_checkpoints' / stage),
        '++trainer.final_hf_model_dir': str(output / 'hf_models' / f'{number:02d}-{stage}'),
        'trainer.group_name': 'sdpo-two-curricula-20261116',
        'trainer.experiment_name': f'sdpo-{arm}-{stage}',
        'custom_reward_function.path': str(root / 'source/verl/utils/reward_score/feedback/__init__.py'),
    })
    return [sys.executable, '-m', 'verl.trainer.main_ppo', '--config-name', 'sdpo', *(k + '=' + v for k, v in settings.items())]


def preflight(root):
    import numpy as np
    import pyarrow.parquet as pq
    from data.preflight_rl_dataset import validate_group
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    source = root / 'source'
    for name, checksum in read(root / 'source_snapshot.json')['source_sha256'].items():
        assert digest(source / name) == checksum, name
    manifest = read(root / 'reference_study.json')
    validate_weights(Path(manifest['base_model']))
    for stage in ['math', 'science']:
        train, validation = manifest['train'][stage], manifest['validation'][stage]
        assert not set(train) & set(validation)
        for name in set(train) | set(validation):
            stat = Path(name).stat()
            assert dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) == manifest['input_file_stats'][name], name
        validate_group(stage + ' train', list(map(Path, train)))
        validate_group(stage + ' test', list(map(Path, validation)))
        if stage == 'math':
            rows = next(pq.ParquetFile(train[0]).iter_batches(batch_size=3000)).to_pylist()
            assert hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest() == manifest['selection'][stage]['first_3000_sha256']
        else:
            total = sum(pq.read_metadata(p).num_rows for p in train)
            indices = np.random.default_rng(42).choice(total, size=3000, replace=False)
            assert hashlib.sha256(json.dumps(indices.tolist()).encode()).hexdigest() == manifest['selection'][stage]['indices_sha256']
        assert manifest['selection'][stage]['retained_after_prompt_filter'] // 32 >= 50
    details = {}
    for arm, steps in ARMS.items():
        model = Path(manifest['base_model'])
        details[arm] = {}
        for number, stage in enumerate(['math', 'science'], 1):
            os.environ.update(TASK=stage, EXPERIMENT=f'sdpo-{arm}-{stage}')
            cmd = command(root, arm, stage, model)
            with initialize_config_dir(version_base=None, config_dir=str(source / 'verl/trainer/config')):
                c = compose(config_name='sdpo', overrides=cmd[5:])
            a, r = c.actor_rollout_ref.actor, c.actor_rollout_ref.rollout
            assert a.policy_loss.loss_mode == 'sdpo' and c.actor_rollout_ref.model.lora_rank == 0
            assert a.strategy == 'fsdp' and c.actor_rollout_ref.model.enable_gradient_checkpointing
            assert a.optim.lr == 1e-5 and a.optim.lr_warmup_steps == 0 and a.optim.lr_scheduler_type == 'constant'
            assert a.optim.optimizer == 'AdamW' and a.optim.weight_decay == .01 and list(a.optim.betas) == [.9, .999]
            assert a.optim.clip_grad == 1.0
            assert c.data.train_batch_size == a.ppo_mini_batch_size == 32 and a.ppo_micro_batch_size_per_gpu == 1 and a.ppo_epochs == 1
            assert r.n == 4 and r.engine_kwargs.vllm.seed == 0 and r.temperature == r.top_p == 1.0 and r.top_k == -1
            assert r.tensor_model_parallel_size == 2 and c.trainer.n_gpus_per_node == 4 and c.ray_kwargs.ray_init.num_cpus == 16
            assert c.data.max_prompt_length == c.data.max_response_length == 2048
            assert c.data.seed == 42 and c.data.train_max_samples == 3000 and c.data.shuffle == (stage == 'science')
            assert c.trainer.total_training_steps == steps and c.trainer.save_freq == -1
            assert not c.trainer.val_before_train and c.trainer.test_freq == -1 and c.trainer.resume_mode == 'disable'
            assert list(a.checkpoint.save_contents) == ['hf_model'] and not a.checkpoint.async_save
            assert a.self_distillation.teacher_path == str(model) and a.self_distillation.teacher_init_alpha == 1.0
            sd = a.self_distillation
            assert sd.teacher_regularization == 'ema' and sd.teacher_update_rate == .05 and sd.alpha == .5
            assert sd.full_logit_distillation and sd.distillation_topk == 100 and sd.distillation_add_tail and sd.dont_reprompt_on_self_success
            for key in ['gradient_mode', 'group_reward_weighting', 'group_reward_gate']:
                assert not hasattr(sd, key), key
            write(root / arm / 'audit' / f'{stage}_command.json', cmd)
            (root / arm / 'audit' / f'{stage}_config.yaml').write_text(OmegaConf.to_yaml(c, resolve=True))
            details[arm][stage] = dict(steps=steps, initial_model=str(model), final_model=c.trainer.final_hf_model_dir)
            model = Path(c.trainer.final_hf_model_dir)
            print(f'CONFIG VERIFIED {arm}/{stage}: steps={steps} lr=1e-5 warmup=0 prompt/response=2048/2048 rollout=4 save_freq=-1 final-HF-only', flush=True)
    plan = dict(method='standard_sdpo', base_model=manifest['base_model'], arms=details,
                driver_sha256=digest(Path(__file__)), snapshot_sha256=digest(root / 'source_snapshot.json'))
    marker = root / 'preflight_passed.json'
    if marker.exists():
        assert read(marker) == plan, 'Configuration changed since preflight'
    else:
        write(marker, plan)
    print('PREFLIGHT PASSED: both independent Math -> Science curricula', flush=True)
    return plan


def run(root, arm):
    assert os.environ.get('SLURM_JOB_ID') and int(os.environ['SLURM_GPUS_ON_NODE']) == 4
    assert int(os.environ['SLURM_CPUS_PER_TASK']) == 16
    plan = read(root / 'preflight_passed.json')
    assert plan['driver_sha256'] == digest(Path(__file__))
    for name, checksum in read(root / 'source_snapshot.json')['source_sha256'].items():
        assert digest(root / 'source' / name) == checksum, name
    output = root / arm
    with (output / 'started.json').open('x') as stream:
        json.dump(dict(job_id=os.environ['SLURM_JOB_ID'], plan=plan['arms'][arm]), stream)
    (output / 'wandb').mkdir(exist_ok=True)
    os.environ.update(WANDB_MODE='offline', WANDB_DIR=str(output / 'wandb'))
    current = Path(plan['base_model'])
    for stage in ['math', 'science']:
        os.environ.update(TASK=stage, EXPERIMENT=f'sdpo-{arm}-{stage}')
        validate_weights(current)
        cmd = command(root, arm, stage, current)
        assert cmd == read(output / 'audit' / f'{stage}_command.json')
        print(f'START TRAIN {arm}/{stage}: {ARMS[arm]} steps; model={current}', flush=True)
        subprocess.run(cmd, cwd=root / 'source', check=True)
        final = Path(plan['arms'][arm][stage]['final_model'])
        validate_weights(final)
        assert not list((output / 'unused_checkpoints').rglob('global_step_*')), 'Unexpected training checkpoint'
        write(output / f'{stage}_complete.json', dict(steps=ARMS[arm], final_model=str(final)))
        current = final
        print(f'STAGE COMPLETE {arm}/{stage}: {current}', flush=True)
    write(output / 'complete.json', dict(job_id=os.environ['SLURM_JOB_ID'], final_model=str(current)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--reference', type=Path)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--arm', choices=ARMS)
    args = p.parse_args()
    root = args.root.resolve()
    if args.prepare:
        assert args.preflight_only and args.reference
        prepare(root, args.reference.resolve())
    sys.path.insert(0, str(root / 'source'))
    if args.preflight_only:
        preflight(root)
    else:
        assert args.arm
        run(root, args.arm)
