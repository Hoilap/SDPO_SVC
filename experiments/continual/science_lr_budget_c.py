"""C arm: no warmup, constant LR matching reference Science's LR integral."""

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def overrides(command):
    return dict(item.split('=', 1) for item in command[5:])


def budget(steps, warmup, peak):
    assert steps > 0 and warmup >= 0 and peak > 0
    rates = [peak * (t / warmup if t < warmup else 1.0) for t in range(steps)]
    return rates, math.fsum(rates) / steps


def verify_source(study):
    manifest = json.loads((study / 'study.json').read_text())
    for name, expected in manifest['source_sha256'].items():
        assert digest(study / 'source' / name) == expected, name
    return manifest


def finish_preflight(study):
    manifest = verify_source(study)
    directory = study / 'logging_probe'
    directory.mkdir()
    os.environ.update(WANDB_MODE='offline', WANDB_DIR=str(directory))
    path = study / 'source/verl/utils/tracking.py'
    spec = importlib.util.spec_from_file_location('c_logging_probe', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    logger = module.Tracking(project_name='SDPO', experiment_name='science-c-cpu-offline-check',
                             default_backend=['console', 'wandb'], config=manifest['configuration'],
                             group_name='science-lr-budget-control')
    import wandb
    assert wandb.run.settings.mode == 'offline'
    logger.log({'startup_probe': 1.0}, step=0)
    wandb.finish()
    (study / 'logging_probe_passed.json').write_text(json.dumps(dict(
        backend='verl.utils.tracking.Tracking', mode='offline', logged_steps=1, device='CPU'))+'\n')
    (study / 'preflight_passed.json').write_text(json.dumps(dict(
        configuration=True, actual_torch_scheduler=True, lr_integral_equal=True,
        reference_recorded_sources_identical=True, science_selection_identical=True,
        dataset_validation=True, offline_logging=True)) + '\n')
    print('C PREFLIGHT PASSED ' + json.dumps(dict(lr=manifest['constant_lr'],
        lr_sum=manifest['c_lr_sum'], steps=manifest['steps'])), flush=True)


def prepare(args):
    project, study, reference = args.project.resolve(), args.study_root.resolve(), args.reference.resolve()
    assert not study.exists(), study
    provenance = json.loads((reference / 'provenance.json').read_text())
    # Preserve the reference's actual training implementation and evaluation.
    for name, expected in provenance['source_sha256'].items():
        assert digest(project / name) == expected, 'Reference source changed: ' + name
    before = provenance['commands']['science']
    old = overrides(before)
    steps = int(old['trainer.total_training_steps'])
    warmup = int(old['actor_rollout_ref.actor.optim.lr_warmup_steps'])
    peak = float(old['actor_rollout_ref.actor.optim.lr'])
    rates, constant = budget(steps, warmup, peak)
    assert (steps, warmup, peak) == (93, 10, 1e-5)
    source = study / 'source'
    source.mkdir(parents=True)
    for name in ['verl', 'data', 'experiments']:
        shutil.copytree(project / name, source / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ['pyproject.toml', 'setup.py', 'setup.cfg', 'requirements.txt']:
        if (project / name).exists():
            shutil.copy2(project / name, source / name)
    (source / 'datasets').symlink_to(project / 'datasets', target_is_directory=True)
    for name in ['science_lr_budget_c.py', 'science_lr_budget_c.sbatch']:
        shutil.copy2(args.overlay_dir / name, source / 'experiments/continual' / name)
    sys.path.insert(0, str(source))
    os.environ.update(USER=os.environ.get('USER', 'dengkn'), TASK='science', EXPERIMENT='science-lr-budget-c')
    output = study / 'runs' / 'JOB_ID'
    replacements = {
        'actor_rollout_ref.actor.optim.lr': repr(constant),
        'actor_rollout_ref.actor.optim.lr_warmup_steps': '0',
        'trainer.group_name': 'science-lr-budget-control',
        'trainer.experiment_name': 'science-lr-budget-c-seed42',
        'trainer.default_local_dir': str(output / 'checkpoints/science'),
        'custom_reward_function.path': str(source / 'verl/utils/reward_score/feedback/__init__.py'),
    }
    command = [sys.executable, *before[1:5],
               *[key + '=' + replacements.get(key, value) for key, value in old.items()]]
    assert set(replacements) <= old.keys()
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(version_base=None, config_dir=str(source / 'verl/trainer/config')):
        config = compose(config_name='sdpo', overrides=command[5:])
        reference_config = compose(config_name='sdpo', overrides=before[5:])
    a = config.actor_rollout_ref.actor
    assert a.optim.lr_scheduler_type == 'constant' and a.optim.lr_warmup_steps == 0
    assert a.ppo_epochs == 1 and a.ppo_mini_batch_size == config.data.train_batch_size == 32
    assert config.actor_rollout_ref.rollout.n == 4
    assert config.data.shuffle and config.data.seed == 42
    assert config.trainer.total_training_steps == steps
    assert config.actor_rollout_ref.model.path == old['actor_rollout_ref.model.path']
    assert config.actor_rollout_ref.model.path == a.self_distillation.teacher_path
    # Exercise the exact scheduler function with real PyTorch optimizer order.
    import torch
    tree = ast.parse((source / 'verl/utils/torch_functional.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == 'get_constant_schedule_with_warmup')
    namespace = dict(Optimizer=torch.optim.Optimizer, LambdaLR=torch.optim.lr_scheduler.LambdaLR)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<frozen-scheduler>', 'exec'), namespace)
    sequences = []
    for lr, count in [(peak, warmup), (constant, 0)]:
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.AdamW([parameter], lr=lr)
        scheduler = namespace[node.name](optimizer, count)
        actual = []
        for _ in range(steps):
            actual.append(optimizer.param_groups[0]['lr'])
            parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            scheduler.step()
        sequences.append(actual)
    assert all(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-20) for x, y in zip(rates, sequences[0]))
    assert math.isclose(math.fsum(sequences[0]), math.fsum(sequences[1]), rel_tol=1e-12)
    from experiments.continual.math_warmup_ab import validate_model
    from data.preflight_rl_dataset import validate_group
    validate_model(Path(config.actor_rollout_ref.model.path))
    train = json.loads(old['data.train_files'])
    validation = json.loads(old['data.val_files'])
    validate_group('C Science training', [Path(p) for p in train])
    validate_group('C held-out evaluation', [Path(p) for p in validation])
    import numpy as np
    import pyarrow.parquet as pq
    counts = [pq.read_metadata(p).num_rows for p in train]
    indices = np.random.default_rng(config.data.seed).choice(sum(counts), size=3000, replace=False)
    assert indices.tolist() == provenance['selection']['science_indices']
    data_hashes = {p: digest(p) for p in train + validation}
    source_hashes = {str(p.relative_to(source)): digest(p)
                     for top in ['verl', 'data', 'experiments']
                     for p in sorted((source / top).rglob('*')) if p.is_file()}
    audit = dict(reference_job=provenance['job_id'], reference_root=str(reference),
                 steps=steps, reference_warmup=warmup, reference_peak_lr=peak,
                 constant_lr=constant, reference_lr_sum=math.fsum(sequences[0]),
                 c_lr_sum=math.fsum(sequences[1]), reference_lr_sequence=sequences[0],
                 c_lr_sequence=sequences[1], scheduler_index='0..T-1; scheduler.step after actor update',
                 command=command, reference_command=before,
                 changed_overrides={k: dict(before=old[k], after=v) for k, v in replacements.items()},
                 configuration=OmegaConf.to_container(config, resolve=True),
                 reference_configuration=OmegaConf.to_container(reference_config, resolve=True),
                 data_sha256=data_hashes, science_indices_sha256=provenance['selection']['science_indices_sha256'],
                 source_sha256=source_hashes, seed=42, logging_mode='offline',
                 limitation='Historical reference did not hash all imported code or dataset bytes at launch; recorded source hashes match, current dataset selection matches.')
    (study / 'study.json').write_text(json.dumps(audit, indent=2, default=str) + '\n')
    (study / 'audit').mkdir()
    (study / 'audit/configuration_audit.json').write_text(json.dumps(dict(
        configurations=[dict(configuration=audit['configuration'])])))
    finish_preflight(study)


def run(args):
    study = args.study_root.resolve()
    manifest = verify_source(study)
    assert (study / 'preflight_passed.json').exists()
    assert (study / 'logging_probe_passed.json').exists()
    for name, expected in manifest['data_sha256'].items():
        assert digest(name) == expected, 'Dataset changed: ' + name
    job = os.environ['SLURM_JOB_ID']
    root = study / 'runs' / job
    root.mkdir(parents=True, exist_ok=False)
    (root / 'wandb').mkdir()
    source = study / 'source'
    os.chdir(source)
    sys.path.insert(0, str(source))
    os.environ.update(PYTHONPATH=str(source), WANDB_MODE='offline', WANDB_DIR=str(root / 'wandb'),
                     USER=os.environ.get('USER', 'dengkn'), TASK='science', EXPERIMENT='science-lr-budget-c-seed42')
    command = [x.replace('/runs/JOB_ID/', '/runs/' + job + '/') for x in manifest['command']]
    (root / 'provenance.json').write_text(json.dumps(dict(manifest, job_id=job, actual_command=command), indent=2)+'\n')
    print('START C ' + json.dumps(dict(job_id=job, lr=manifest['constant_lr'], warmup=0,
                                       reference_job=manifest['reference_job'])), flush=True)
    subprocess.run(command, check=True)
    from experiments.continual.math_warmup_ab import evaluate, validate_model
    validation = json.loads(overrides(command)['data.val_files'])
    math_files = validation[:3]
    reference = Path(manifest['reference_root'])
    # Identical evaluator, n=8 and max_response_length=8192, as historical B.
    # Both old- and new-task scores at every retained checkpoint.
    results = {}
    for step in [10, 33, 66, 93]:
        target = root / 'hf_models' / f'science_step_{step}'
        actor = root / 'checkpoints/science' / f'global_step_{step}' / 'actor'
        subprocess.run([sys.executable, '-m', 'verl.model_merger', 'merge', '--backend', 'fsdp',
                        '--local_dir', str(actor), '--target_dir', str(target)], check=True)
        validate_model(target)
        evaluate(source, root, target, f'science_step_{step}', validation, math_files)
        results[str(step)] = json.loads((root / 'evaluation' / f'science_step_{step}' / '0.metrics.json').read_text())
        (root / 'metrics_by_step.json').write_text(json.dumps(results, indent=2)+'\n')
    comparison = dict(reference_root=str(reference), c_root=str(root),
                      baseline=str(reference / 'evaluation/after_math'),
                      reference_final=str(reference / 'evaluation/science_step_93'),
                      c_final=str(root / 'evaluation/science_step_93'),
                      scoring='Original metrics and generations retained as gzip for format re-scoring.')
    (root / 'comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')
    print('COMPLETE C ' + str(root), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--finish-preflight', action='store_true',
                      help='Finish the logging check after numerical/data checks wrote study.json')
    parser.add_argument('--study-root', type=Path, required=True)
    parser.add_argument('--project', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--overlay-dir', type=Path)
    args = parser.parse_args()
    if args.prepare:
        assert args.project and args.reference and args.overlay_dir
        prepare(args)
    elif args.finish_preflight:
        sys.path.insert(0, str(args.study_root.resolve() / 'source'))
        finish_preflight(args.study_root.resolve())
    else:
        run(args)


if __name__ == '__main__':
    main()
