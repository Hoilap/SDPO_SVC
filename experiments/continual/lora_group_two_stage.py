"""LoRA Math -> Science, 50 steps each, normalized reward weights without gating."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from experiments.continual.math_warmup_ab import training_command, validate_model

STAGES = ('math', 'science')


def plans(source, root, manifest):
    result = []
    model = Path(manifest['base_model'])
    for i, stage in enumerate(STAGES, 1):
        command = training_command(source, root, stage, model, manifest['train'][stage],
                                   manifest['validation'][stage], 42, 0)
        command[2] = 'experiments.continual.lora_sdpo_train'
        overrides = dict(item.split('=', 1) for item in command[5:])
        overrides.update({
            'actor_rollout_ref.model.lora_rank': '64',
            'actor_rollout_ref.model.lora_alpha': '128',
            'actor_rollout_ref.model.target_modules': 'all-linear',
            'actor_rollout_ref.model.external_lib': 'experiments.continual.lora_worker_patch',
            'actor_rollout_ref.model.enable_gradient_checkpointing': 'False',
            'actor_rollout_ref.rollout.load_format': 'safetensors',
            'actor_rollout_ref.rollout.response_length': '2048',
            'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu': '2',
            'actor_rollout_ref.actor.self_distillation.gradient_mode': 'direct',
            'actor_rollout_ref.actor.self_distillation.group_reward_gate': 'False',
            'actor_rollout_ref.actor.self_distillation.group_reward_weighting': 'abs_advantage',
            'actor_rollout_ref.actor.self_distillation.group_reward_epsilon': '1e-6',
            'trainer.group_name': 'lora-group-weights-math-science50',
            'trainer.experiment_name': 'lora-absadv-no-gate-w0-' + stage,
            'trainer.total_training_steps': '50', 'trainer.save_freq': '50',
            '+trainer.warmup_checkpoint_steps': '[50]', 'trainer.max_actor_ckpt_to_keep': '1',
            'data.dataloader_num_workers': '0',
        })
        target = root / 'hf_models' / f'{i:02d}-{stage}-raw'
        result.append(dict(stage=stage, initial=str(model), target=str(target),
                           command=command[:5] + [k + '=' + v for k, v in overrides.items()]))
        model = target
    return result


def evaluation_command(source, root, model, name, files, preflight=False):
    command = [sys.executable, str(source / 'experiments/continual/warmup_ab_evaluate.py'),
               '--model', str(model), '--name', name, '--val-files', *files,
               '--output-root', str(root), '--agent-loop-workers', '2',
               '--scorer', str(source / 'verl/utils/reward_score/feedback/__init__.py')]
    return command + (['--preflight-only'] if preflight else [])


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def audit(source, manifest, stages):
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from data.preflight_rl_dataset import validate_group
    from verl.trainer.ppo.sdpo_group import compute_sdpo_group_weights
    validate_model(Path(manifest['base_model']))
    configs, stats = {}, {}
    for plan in stages:
        stage = plan['stage']
        with initialize_config_dir(version_base=None, config_dir=str(source / 'verl/trainer/config')):
            config = compose(config_name='sdpo', overrides=plan['command'][5:])
        actor = config.actor_rollout_ref.actor
        sd = actor.self_distillation
        assert config.actor_rollout_ref.model.lora_rank == 64
        assert config.actor_rollout_ref.model.lora_alpha == 128
        assert config.actor_rollout_ref.model.external_lib == 'experiments.continual.lora_worker_patch'
        assert config.actor_rollout_ref.model.path == sd.teacher_path == plan['initial']
        assert sd.gradient_mode == 'direct' and not sd.group_reward_gate
        assert sd.group_reward_weighting == 'abs_advantage'
        assert sd.teacher_update_rate == 0.05 and sd.alpha == 0.5 and sd.distillation_topk == 100
        assert actor.optim.lr == 1e-5 and actor.optim.lr_warmup_steps == 0
        assert actor.ppo_micro_batch_size_per_gpu == 2
        assert config.trainer.total_training_steps == 50 and config.trainer.warmup_checkpoint_steps == [50]
        assert config.data.seed == 42 and config.data.train_batch_size == 32
        assert config.data.train_max_samples == 3000 and config.data.shuffle == (stage == 'science')
        assert config.actor_rollout_ref.rollout.n == 4
        configs[stage] = OmegaConf.to_container(config, resolve=True)
        for split in ('train', 'validation'):
            paths = list(map(Path, manifest[split][stage]))
            validate_group(stage + ' ' + split, paths)
            for path in paths:
                st = path.stat()
                stats[str(path)] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
    for rewards, expected in [([0.] * 4, [1.] * 4), ([1.] * 4, [1.] * 4),
                              ([0., 0., 0., 1.], [2/3, 2/3, 2/3, 2.])]:
        weights, _, _ = compute_sdpo_group_weights(torch.tensor(rewards)[:, None], ['probe'] * 4,
                                                   torch.ones(4, dtype=torch.bool), gate=False,
                                                   weighting='abs_advantage', epsilon=1e-6)
        torch.testing.assert_close(weights, torch.tensor(expected))
    hashes = {}
    for directory in ('verl', 'experiments/continual', 'data'):
        for path in sorted((source / directory).rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.yaml', '.sbatch'):
                hashes[str(path.relative_to(source))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(configs=configs, input_stats=stats, source_sha256=hashes, plans=stages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'root', 'manifest'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    source, root = args.source.resolve(), args.root.resolve()
    manifest = json.loads(args.manifest.read_text())
    stages = plans(source, root, manifest)
    if args.dry_run:
        print(json.dumps(stages, indent=2))
        return
    os.environ.update(TASK='configuration-audit', EXPERIMENT='lora-group-weights-preflight')
    evidence = audit(source, manifest, stages)
    if args.preflight_only:
        for plan in stages:
            subprocess.run(evaluation_command(source, root / 'preflight_evaluation', manifest['base_model'],
                                              plan['stage'], manifest['validation'][plan['stage']], True),
                           cwd=source, check=True)
        write_json(root / 'preflight.json', evidence)
        print('PREFLIGHT PASSED: LoRA Math 50 -> Science 50, abs_advantage, gate=False', flush=True)
        return
    assert os.environ.get('SLURM_JOB_ID'), 'Submit through Slurm'
    assert evidence == json.loads((root / 'preflight.json').read_text()), 'Source/config/data changed after preflight'
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'started.json').open('x') as stream:
        json.dump(dict(job_id=os.environ['SLURM_JOB_ID']), stream)
    (root / 'wandb').mkdir(exist_ok=True)
    os.environ.update(WANDB_MODE='offline', WANDB_DIR=str(root / 'wandb'))
    for plan in stages:
        stage = plan['stage']
        os.environ.update(TASK=stage, EXPERIMENT='lora-absadv-no-gate-' + stage)
        subprocess.run(plan['command'], cwd=source, check=True)
        checkpoint = root / 'checkpoints' / stage / 'global_step_50/actor'
        subprocess.run([sys.executable, '-m', 'experiments.continual.lora_export',
                        '--base', plan['initial'], '--checkpoint', str(checkpoint),
                        '--target', plan['target']], cwd=source, check=True)
        validate_model(Path(plan['target']))
        write_json(root / (stage + '_complete.json'), dict(model=plan['target'], steps=50))
    write_json(root / 'training_complete.json', dict(job_id=os.environ['SLURM_JOB_ID'], stages=stages))
    for i, plan in enumerate(stages, 1):
        subprocess.run(evaluation_command(source, root / 'evaluation', plan['target'],
                                          f'{i:02d}-' + plan['stage'], manifest['validation'][plan['stage']]),
                       cwd=source, check=True)
    write_json(root / 'complete.json', dict(job_id=os.environ['SLURM_JOB_ID'], stages=stages))


if __name__ == '__main__':
    main()
