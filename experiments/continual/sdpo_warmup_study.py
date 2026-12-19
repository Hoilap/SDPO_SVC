"""Freeze and audit the current SDPO try profile, then run warmup=0 end to end.

The historical warmup=10 boundary models are re-tested with identical current
test inputs. Training stays on the existing profile, including its seed policy.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys


OVERLAYS = ['sdpo_warmup_study.py', 'sdpo_no_warmup.sbatch', 'evaluate_stage.py',
            'collect_sdpo_warmup_results.py', 'rescore_warmup_formats.py']
STAGES = ['01-math', '02-science', '03-tool', '04-code']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment(study, output, warmup):
    source = study / 'source'
    engine = (source / 'experiments/continual/run_sdpo_svc_cl.sh').read_text()
    # Discard inherited engine overrides so the frozen current profile supplies
    # its defaults. Keep Slurm allocation, compiler, proxy and system variables.
    names = set(re.findall(r'^(?:export )?([A-Z][A-Z0-9_]*)=', engine, re.M))
    env = {k:v for k,v in os.environ.items() if k not in names}
    env.pop('VALID_FREQ', None)
    manifest = json.loads((study / 'study.json').read_text())
    env.update(PROJECT_ROOT=str(source), OUTPUT_ROOT=str(output),
               BASE_MODEL=manifest['base_model'], LR_WARMUP_STEPS=str(warmup),
               SDPO_CONDA_ROOT='/share/home/dengkn/miniconda3',
               WANDB_MODE='offline',
               EVAL_DUMP_GENERATIONS='true', PYTHONUNBUFFERED='1',
               PYTHONPATH=str(source), TASK='configuration-audit', EXPERIMENT='configuration-audit')
    return env


def commands(study, output, warmup):
    source = study / 'source'
    result = subprocess.run(['bash', str(source / 'experiments/continual/sdpo_try.sh'), '--dry-run'],
                            cwd=source, env=environment(study, output, warmup),
                            check=True, text=True, capture_output=True)
    marker = 'DRY-RUN: python3 -m verl.trainer.main_ppo '
    return [shlex.split(line[len('DRY-RUN: '):]) for line in result.stdout.splitlines()
            if line.startswith(marker)]


def audit(study, output):
    zero, ten = commands(study, output, 0), commands(study, output, 10)
    assert len(zero) == len(ten) == 4
    for a, b in zip(zero, ten):
        assert [x.replace('optim.lr_warmup_steps=0', 'optim.lr_warmup_steps=10') for x in a] == b
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    env = environment(study, output, 0)
    for key in ['TASK', 'EXPERIMENT', 'USER']:
        os.environ[key] = env.get(key, 'dengkn')
    configs = []
    for stage, command in zip(STAGES, zero):
        with initialize_config_dir(version_base=None, config_dir=str(study / 'source/verl/trainer/config')):
            config = compose(config_name='sdpo', overrides=command[5:])
            actor = config.actor_rollout_ref.actor
            assert actor.optim.lr_warmup_steps == 0 and actor.optim.lr == 1e-5
            assert actor.optim.lr_scheduler_type == 'constant'
            assert actor.policy_loss.loss_mode == 'sdpo'
            assert config.data.train_max_samples == 3000 and config.data.shuffle is False
            assert config.actor_rollout_ref.rollout.n == 4
            assert config.trainer.total_epochs == 1 and config.trainer.n_gpus_per_node == 4
            configs.append(dict(stage=stage, configuration=OmegaConf.to_container(config, resolve=True)))
    (output / 'configuration_audit.json').write_text(json.dumps(dict(
        training_command_changes=['actor_rollout_ref.actor.optim.lr_warmup_steps: 10 -> 0'],
        commands_w0=zero, commands_w10=ten, configurations=configs), indent=2, default=str)+'\n')
    print('CONFIGURATION AUDIT PASSED: four stages; only training override changed is warmup 10 -> 0', flush=True)


def probe_logging(study):
    """Exercise the exact Tracking constructor before allocating any GPU."""
    config = json.loads((study / 'audit/configuration_audit.json').read_text())['configurations'][0]['configuration']
    directory = study / 'logging_probe'
    directory.mkdir()
    os.environ['WANDB_MODE'] = 'offline'
    os.environ['WANDB_DIR'] = str(directory)
    path = study / 'source/verl/utils/tracking.py'
    spec = importlib.util.spec_from_file_location('sdpo_logging_probe', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    logger = module.Tracking(project_name='SDPO', experiment_name='cpu-offline-startup-check',
                             default_backend=['console', 'wandb'], config=config,
                             group_name='warmup-startup-check')
    import wandb
    assert wandb.run.settings.mode == 'offline'
    logger.log({'startup_probe': 1.0}, step=0)
    wandb.finish()
    (study / 'logging_probe_passed.json').write_text(json.dumps(dict(
        backend='verl.utils.tracking.Tracking', mode='offline', logged_steps=1, device='CPU'))+'\n')
    print('OFFLINE TRACKING INIT/LOG/FINISH PROBE PASSED ON CPU', flush=True)


def prepare(args):
    project, study = args.project.resolve(), args.study_root.resolve()
    assert not study.exists(), f'Refusing to overwrite {study}'
    # The sole evaluator patch opts into saved generations; ensure its parent
    # source is the version inspected before preparing this study.
    assert digest(project / 'experiments/continual/evaluate_stage.py') == args.expected_evaluator_sha256
    reference = project / 'outputs/sdpo_cl_try' / args.reference_job
    base = (project / '../model/Qwen3-4B-Instruct-2507').resolve()
    assert (base / 'config.json').is_file()
    for stage in STAGES:
        model = reference / 'hf_models' / f'{stage}-raw'
        assert (model / 'config.json').is_file() and list(model.glob('*.safetensors')), model
    source = study / 'source'
    source.mkdir(parents=True)
    for name in ['verl', 'data', 'experiments']:
        shutil.copytree(project / name, source / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ['pyproject.toml', 'setup.py', 'setup.cfg', 'requirements.txt']:
        if (project / name).exists(): shutil.copy2(project / name, source / name)
    (source / 'datasets').symlink_to((project / 'datasets').resolve(), target_is_directory=True)
    for name in OVERLAYS:
        shutil.copy2(args.overlay_dir / name, source / 'experiments/continual' / name)
    hashes = {str(p.relative_to(source)):digest(p) for top in ['verl', 'data', 'experiments']
              for p in sorted((source / top).rglob('*')) if p.is_file()}
    manifest = dict(reference_job=args.reference_job, reference_root=str(reference), base_model=str(base),
                    source_project=str(project), source_commit=subprocess.check_output(
                        ['git', 'rev-parse', 'HEAD'], cwd=project, text=True).strip(),
                    source_sha256=hashes, task_order=STAGES, warmup_steps=0, logging_mode='offline',
                    evaluation='Current full tests, eight responses per question; preserve generations for format re-scoring.',
                    limitation='Historical warmup=10 training code was not fully frozen; reference comparison is a pilot, not a new matched-seed replication.')
    (study / 'study.json').write_text(json.dumps(manifest, indent=2)+'\n')
    audit(study, study / 'audit')
    if args.reuse_preflight_from:
        previous = args.reuse_preflight_from.resolve()
        old = check_sources(previous)
        assert (previous / 'preflight_passed.json').is_file()
        assert old['base_model'] == manifest['base_model']
        # The driver may change logging/reuse mechanics. All training, data
        # preprocessing, scoring, configs and evaluation files must be exact.
        excluded = {'experiments/continual/sdpo_warmup_study.py'}
        old_hashes = {k:v for k,v in old['source_sha256'].items() if k not in excluded}
        new_hashes = {k:v for k,v in hashes.items() if k not in excluded}
        assert old_hashes == new_hashes, 'Preflight reuse requires identical data/training/evaluation sources'
        prepared = study / 'dataset_preflight'
        prepared.mkdir()
        for name in ['eval_data', 'train_data']:
            subprocess.run(['cp', '-a', '--reflink=auto', str(previous / 'dataset_preflight' / name), str(prepared / name)], check=True)
        shutil.copy2(previous / 'dataset_comparability.json', study / 'dataset_comparability.json')
        manifest['reused_preflight_from'] = str(previous)
        (study / 'study.json').write_text(json.dumps(manifest, indent=2)+'\n')
        (study / 'preflight_passed.json').write_text(json.dumps(dict(source_sha256=hashes,
            reused_from=str(previous), justification='All source files except logging/reuse driver match the validated previous study.'))+'\n')
        print('VERIFIED PREFLIGHT REUSED ' + str(previous), flush=True)
    probe_logging(study)
    print('PREPARED ' + str(study), flush=True)


def check_sources(study):
    manifest = json.loads((study / 'study.json').read_text())
    for name, expected in manifest['source_sha256'].items():
        assert digest(study / 'source' / name) == expected, name
    return manifest


def run(args):
    study = args.study_root.resolve()
    manifest = check_sources(study)
    source = study / 'source'
    if args.preflight:
        output = study / 'dataset_preflight'
        env = environment(study, output, 0)
        subprocess.run(['bash', str(source / 'experiments/continual/sdpo_try.sh'), '--preflight'],
                       cwd=source, env=env, check=True)
        (study / 'preflight_passed.json').write_text(json.dumps(dict(source_sha256=manifest['source_sha256']))+'\n')
        return
    assert (study / 'preflight_passed.json').is_file(), 'Complete dataset preflight before submission'
    assert (study / 'logging_probe_passed.json').is_file(), 'Validate offline tracking before submission'
    job = os.environ['SLURM_JOB_ID']
    output = study / 'runs' / job
    output.mkdir(parents=True, exist_ok=False)
    # Reuse this study's preflight products as independent files (no hardlinks
    # to historical baseline data that a preprocessor could overwrite).
    for name in ['eval_data', 'train_data']:
        prepared = study / 'dataset_preflight' / name
        if prepared.exists():
            subprocess.run(['cp', '-a', '--reflink=auto', str(prepared), str(output / name)], check=True)
    audit(study, output)
    (output / 'provenance.json').write_text(json.dumps(dict(manifest, job_id=job, output_root=str(output)), indent=2)+'\n')
    env = environment(study, output, 0)
    print('START SDPO-CL ALL-STAGE WARMUP=0 ' + str(output), flush=True)
    subprocess.run(['bash', str(source / 'experiments/continual/sdpo_try.sh')], cwd=source, env=env, check=True)
    for stage in STAGES:
        name = 'SDPO-CL-' + stage
        # The shared evaluator replaces plan.json at each stage. Recover each
        # stage's actual test file list from its saved invocation instead.
        invocation = json.loads((output / 'evaluation/test' / name / 'invocation.json').read_text())
        val_files = json.loads(next(x.split('=', 1)[1] for x in invocation if x.startswith('data.val_files=')))
        model = Path(manifest['reference_root']) / 'hf_models' / f'{stage}-raw'
        print('START MATCHED REFERENCE TEST ' + stage, flush=True)
        subprocess.run([sys.executable, str(source / 'experiments/continual/evaluate_stage.py'),
                        '--model', str(model), '--name', name, '--output-root',
                        str(output / 'evaluation/reference_w10'), '--agent-loop-workers', '2',
                        '--dump-generations', '--val-files', *val_files], cwd=source, env=env, check=True)
    subprocess.run([sys.executable, str(source / 'experiments/continual/collect_sdpo_warmup_results.py'),
                    '--root', str(output)], cwd=source, env=env, check=True)
    print('COMPLETE SDPO WARMUP STUDY ' + str(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--project', type=Path)
    parser.add_argument('--study-root', type=Path, required=True)
    parser.add_argument('--overlay-dir', type=Path)
    parser.add_argument('--reuse-preflight-from', type=Path)
    parser.add_argument('--reference-job', default='124450')
    parser.add_argument('--expected-evaluator-sha256', default='4a0517efebda13b464bb5222e1fbbcf698184f078101096deb2b165e63c8b304')
    args = parser.parse_args()
    if args.prepare:
        assert args.project and args.overlay_dir
        prepare(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
