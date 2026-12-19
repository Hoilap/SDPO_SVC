"""Base -> Math -> Science, with constant budget-matched LR in both stages."""

import argparse
import ast
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from experiments.continual.science_lr_budget_c import budget, digest, finish_preflight, overrides, verify_source


def prepare(args):
    project, study, reference = args.project.resolve(), args.study_root.resolve(), args.reference.resolve()
    assert not study.exists(), study
    previous = json.loads((reference / 'provenance.json').read_text())
    for name, expected in previous['source_sha256'].items():
        assert digest(project / name) == expected, name
    source = study / 'source'
    source.mkdir(parents=True)
    for name in ['verl', 'data', 'experiments']:
        shutil.copytree(project / name, source / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ['pyproject.toml', 'setup.py', 'setup.cfg', 'requirements.txt']:
        if (project / name).exists():
            shutil.copy2(project / name, source / name)
    (source / 'datasets').symlink_to(project / 'datasets', target_is_directory=True)
    for name in ['science_lr_budget_c.py', 'math_science_lr_budget_c.py', 'math_science_lr_budget_c.sbatch']:
        shutil.copy2(args.overlay_dir / name, source / 'experiments/continual' / name)
    sys.path.insert(0, str(source))
    os.environ.update(USER=os.environ.get('USER', 'dengkn'), TASK='math', EXPERIMENT='math-science-constant-c')
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from experiments.continual.math_warmup_ab import validate_model
    from data.preflight_rl_dataset import validate_group
    import numpy as np
    import pyarrow.parquet as pq
    import torch

    base = Path(previous['base_model'])
    validate_model(base)
    output = study / 'runs/JOB_ID'
    math_model = output / 'hf_models/01-math'
    stages, files = {}, set()
    tree = ast.parse((source / 'verl/utils/torch_functional.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == 'get_constant_schedule_with_warmup')
    namespace = dict(Optimizer=torch.optim.Optimizer, LambdaLR=torch.optim.lr_scheduler.LambdaLR)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<frozen-scheduler>', 'exec'), namespace)
    for stage in ['math', 'science']:
        before = previous['commands'][stage]
        old = overrides(before)
        steps = int(old['trainer.total_training_steps'])
        warmup = int(old['actor_rollout_ref.actor.optim.lr_warmup_steps'])
        peak = float(old['actor_rollout_ref.actor.optim.lr'])
        assert (steps, warmup, peak) == (93, 10, 1e-5)
        rates, constant = budget(steps, warmup, peak)
        initial = base if stage == 'math' else math_model
        changed = {
            'actor_rollout_ref.model.path': str(initial),
            'actor_rollout_ref.actor.self_distillation.teacher_path': str(initial),
            'actor_rollout_ref.actor.optim.lr': repr(constant),
            'actor_rollout_ref.actor.optim.lr_warmup_steps': '0',
            'trainer.group_name': 'math-science-lr-budget-c',
            'trainer.experiment_name': 'constant-c-seed42-' + stage,
            'trainer.default_local_dir': str(output / 'checkpoints' / stage),
            'custom_reward_function.path': str(source / 'verl/utils/reward_score/feedback/__init__.py'),
        }
        assert changed.keys() <= old.keys()
        command = [sys.executable, *before[1:5], *[k+'='+changed.get(k, v) for k, v in old.items()]]
        with initialize_config_dir(version_base=None, config_dir=str(source / 'verl/trainer/config')):
            config = compose(config_name='sdpo', overrides=command[5:])
        actor = config.actor_rollout_ref.actor
        assert actor.optim.lr_scheduler_type == 'constant' and actor.optim.lr_warmup_steps == 0
        assert actor.ppo_epochs == 1 and actor.ppo_mini_batch_size == config.data.train_batch_size == 32
        assert config.actor_rollout_ref.rollout.n == 4
        assert config.data.seed == 42 and config.data.shuffle == (stage == 'science')
        assert config.trainer.resume_mode == 'disable' and config.trainer.total_training_steps == 93
        assert config.actor_rollout_ref.model.path == actor.self_distillation.teacher_path == str(initial)
        actual_sequences = []
        for lr, count in [(peak, warmup), (constant, 0)]:
            p = torch.nn.Parameter(torch.tensor(1.0))
            optimizer = torch.optim.AdamW([p], lr=lr)
            scheduler = namespace[node.name](optimizer, count)
            actual = []
            for _ in range(steps):
                actual.append(optimizer.param_groups[0]['lr'])
                p.grad = torch.ones_like(p)
                optimizer.step()
                scheduler.step()
            actual_sequences.append(actual)
        assert all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-20)
                   for a, b in zip(rates, actual_sequences[0]))
        assert math.isclose(math.fsum(actual_sequences[0]), math.fsum(actual_sequences[1]), rel_tol=1e-12)
        train, validation = json.loads(old['data.train_files']), json.loads(old['data.val_files'])
        validate_group(stage + ' training', [Path(p) for p in train])
        validate_group(stage + ' evaluation', [Path(p) for p in validation])
        files.update(train + validation)
        if stage == 'math':
            rows = next(pq.ParquetFile(train[0]).iter_batches(batch_size=3000)).to_pylist()
            import hashlib
            assert hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest() == previous['selection']['math_first_3000_sha256']
        else:
            total = sum(pq.read_metadata(p).num_rows for p in train)
            indices = np.random.default_rng(42).choice(total, size=3000, replace=False)
            assert indices.tolist() == previous['selection']['science_indices']
        stages[stage] = dict(command=command, reference_command=before,
            configuration=OmegaConf.to_container(config, resolve=True),
            changed_overrides={k: dict(before=old[k], after=v) for k, v in changed.items() if old[k] != v},
            constant_lr=constant, steps=steps, reference_lr_sequence=actual_sequences[0],
            c_lr_sequence=actual_sequences[1], reference_lr_sum=math.fsum(rates), c_lr_sum=constant*steps)
        print('STAGE VERIFIED ' + json.dumps(dict(stage=stage, initial_model=str(initial),
            constant_lr=constant, warmup=0, steps=steps)), flush=True)
    hashes = {str(p.relative_to(source)): digest(p)
              for top in ['verl', 'data', 'experiments'] for p in sorted((source / top).rglob('*'))
              if p.is_file() and p.suffix != '.pyc' and '__pycache__' not in p.parts}
    manifest = dict(reference_job=previous['job_id'], reference_root=str(reference),
        base_model=str(base), from_base=True, task_order=['math', 'science'], stages=stages,
        source_sha256=hashes, data_sha256={p: digest(p) for p in sorted(files)},
        seed=42, constant_lr=stages['math']['constant_lr'], steps=93,
        configuration=stages['math']['configuration'], c_lr_sum=stages['math']['c_lr_sum'],
        total_lr_sum=sum(s['c_lr_sum'] for s in stages.values()),
        repository_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=project, text=True).strip(),
        limitation='Historical reference hashed selected sources and selection, not all imported files or dataset bytes at launch.')
    (study / 'study.json').write_text(json.dumps(manifest, indent=2)+'\n')
    finish_preflight(study)


def run(args):
    study = args.study_root.resolve()
    manifest = verify_source(study)
    assert manifest['from_base'] and manifest['task_order'] == ['math', 'science']
    assert (study / 'preflight_passed.json').is_file() and (study / 'logging_probe_passed.json').is_file()
    for name, expected in manifest['data_sha256'].items():
        assert digest(name) == expected, name
    job = os.environ['SLURM_JOB_ID']
    source, root = study / 'source', study / 'runs' / job
    root.mkdir(parents=True, exist_ok=False)
    (root / 'wandb').mkdir()
    os.chdir(source)
    sys.path.insert(0, str(source))
    os.environ.update(PYTHONPATH=str(source), WANDB_MODE='offline', WANDB_DIR=str(root / 'wandb'),
                     USER=os.environ.get('USER', 'dengkn'))
    commands = {stage: [x.replace('/runs/JOB_ID/', '/runs/'+job+'/') for x in entry['command']]
                for stage, entry in manifest['stages'].items()}
    math_model = root / 'hf_models/01-math'
    for stage, model in [('math', manifest['base_model']), ('science', str(math_model))]:
        values = overrides(commands[stage])
        assert values['actor_rollout_ref.model.path'] == values['actor_rollout_ref.actor.self_distillation.teacher_path'] == model
        assert values['actor_rollout_ref.actor.optim.lr_warmup_steps'] == '0'
    (root / 'provenance.json').write_text(json.dumps(dict(manifest, job_id=job, actual_commands=commands), indent=2)+'\n')
    from experiments.continual.math_warmup_ab import evaluate, validate_model

    def merge(stage, step, target):
        actor = root / 'checkpoints' / stage / f'global_step_{step}/actor'
        subprocess.run([sys.executable, '-m', 'verl.model_merger', 'merge', '--backend', 'fsdp',
                        '--local_dir', str(actor), '--target_dir', str(target)], check=True)
        validate_model(target)

    for stage in ['math', 'science']:
        os.environ.update(TASK=stage, EXPERIMENT='constant-c-seed42-'+stage)
        print('START FROM-BASE C ' + json.dumps(dict(stage=stage,
            initial_model=overrides(commands[stage])['actor_rollout_ref.model.path'],
            lr=manifest['stages'][stage]['constant_lr'], warmup=0)), flush=True)
        subprocess.run(commands[stage], check=True)
        if stage == 'math':
            merge(stage, 93, math_model)
    math_files = json.loads(overrides(commands['math'])['data.val_files'])
    validation = json.loads(overrides(commands['science'])['data.val_files'])
    evaluate(source, root, math_model, 'after_math', math_files, math_files)
    results = {}
    for step in [10, 33, 66, 93]:
        model = root / 'hf_models' / f'science_step_{step}'
        merge('science', step, model)
        evaluate(source, root, model, f'science_step_{step}', validation, math_files)
        results[str(step)] = json.loads((root / 'evaluation' / f'science_step_{step}/0.metrics.json').read_text())
        (root / 'metrics_by_step.json').write_text(json.dumps(results, indent=2)+'\n')
    print('COMPLETE FROM-BASE C ' + str(root), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--study-root', type=Path, required=True)
    parser.add_argument('--project', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--overlay-dir', type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
