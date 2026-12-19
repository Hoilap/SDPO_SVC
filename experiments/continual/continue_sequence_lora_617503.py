"""Continue the frozen 617503 Math model through Science, Tool and Code."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


PROJECT = Path('/share/home/dengkn/SDPO_SVC')
PARENT = PROJECT / 'outputs/lora_science50/study-20261111-sequence-w0/sequence'
STAGES = ['math', 'science', 'tool', 'code']


def command(original, source, root, stage, model, manifest):
    return original.replace(original.a4_command(source, root, stage, model, manifest), {
        'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu': '2',
        'actor_rollout_ref.actor.self_distillation.gradient_mode': 'sequence_pg',
        'actor_rollout_ref.actor.self_distillation.sequence_reward_reduction': 'mean',
        'actor_rollout_ref.rollout.response_length': '2048',
        'trainer.group_name': 'sequence-js-lora-617503-continuation',
        'trainer.experiment_name': 'sequence-js-lora-mb2-' + stage,
        'trainer.val_before_train': 'False',
        'trainer.test_freq': '-1',
    })


def summarize(original, root):
    records = {}
    lines = ['# Seq JS SDPO LoRA — continuation of 617503', '',
             'Training: no validation; micro-batch-size per GPU = 2.',
             'Full cumulative stage tests: 8 responses per question, response limit 8192.', '',
             '| Stage | Test source / metric | Score (%) |', '|---|---|---:|']
    for stage in STAGES:
        marker = root / (stage + '_complete.json')
        if not marker.exists():
            continue
        entry = json.loads(marker.read_text())
        result = json.loads(Path(entry['metrics']).read_text())
        scores = {key: value for key, value in result['metrics'].items()
                  if key.startswith('val-core/') and key.endswith('/acc/mean@8')}
        assert scores, 'Full test has no mean@8 accuracy metrics'
        records[stage] = dict(model=entry['model'], metrics_file=entry['metrics'],
                              num_questions=result['num_questions'], scores=scores)
        for key, value in sorted(scores.items()):
            lines.append(f'| {stage} | {key} | {100 * value:.2f} |')
    original.write(root / 'test_results.json', records)
    (root / 'test_results.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    from data.preflight_rl_dataset import validate_group
    from experiments.continual import lora_study as original
    from experiments.continual.a_group_four_stage_restart import validate_weights
    from experiments.continual.a_group_four_stage_w0 import archive_generations

    source = Path(os.environ['LORA_SOURCE_ROOT']).resolve()
    root = Path(os.environ['LORA_STUDY_ROOT']).resolve()
    assert source == PROJECT / '.runtime/lora-20261111-sequence-w0'
    assert Path(original.__file__).resolve().is_relative_to(source)
    assert (PARENT / 'complete.json').is_file()
    initial = PARENT / 'hf_models/step_93'
    validate_weights(initial)
    manifest = json.loads((PROJECT / 'outputs/lora_science50/study-20261111-math-reuse/parent.json').read_text())
    baseline = json.loads((PARENT / 'commands.json').read_text())[0]
    baseline_overrides = dict(item.split('=', 1) for item in baseline[5:])
    assert baseline_overrides['actor_rollout_ref.actor.self_distillation.gradient_mode'] == 'sequence_pg'
    assert original.STEPS == dict(math=93, science=50, tool=93, code=93)
    audited = {}
    current = initial
    for stage in STAGES[1:]:
        os.environ.update(TASK=stage, EXPERIMENT='sequence-js-lora-mb2-' + stage)
        cmd = command(original, source, root, stage, current, manifest)
        config = original.compose(source, cmd)
        actor = config['actor_rollout_ref']['actor']
        model = config['actor_rollout_ref']['model']
        teacher = actor['self_distillation']
        assert actor['ppo_micro_batch_size_per_gpu'] == 2 and not actor['use_dynamic_bsz']
        assert teacher['gradient_mode'] == 'sequence_pg'
        assert teacher['sequence_reward_reduction'] == 'mean'
        assert teacher['alpha'] == 0.5 and teacher['full_logit_distillation']
        assert teacher['teacher_update_rate'] == 0.05 and teacher['teacher_path'] == str(current)
        assert model['path'] == str(current) and model['lora_rank'] == 64 and model['lora_alpha'] == 128
        assert actor['optim']['lr'] == 1e-5 and actor['optim']['lr_warmup_steps'] == 0
        assert config['trainer']['val_before_train'] is False and config['trainer']['test_freq'] == -1
        assert config['trainer']['total_training_steps'] == original.STEPS[stage]
        assert config['trainer']['warmup_checkpoint_steps'] == [original.STEPS[stage]]
        assert config['data']['max_response_length'] == config['actor_rollout_ref']['rollout']['response_length'] == 2048
        assert config['data']['shuffle'] is True and config['data']['seed'] == 42
        for kind in ['train', 'val']:
            validate_group(stage + ' ' + kind, list(map(Path, config['data'][kind + '_files'])))
        audited[stage] = dict(command=cmd, config=config)
        current = root / 'hf_models' / f'{STAGES.index(stage)+1:02d}-{stage}-raw'
    source_hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for directory in ['experiments/continual', 'verl']
                     for p in sorted((source / directory).rglob('*'))
                     if p.is_file() and p.suffix in ['.py', '.yaml']}
    input_stats = {p: dict(size=Path(p).stat().st_size, mtime_ns=Path(p).stat().st_mtime_ns)
                   for kind in ['train', 'validation'] for s in STAGES for p in manifest[kind][s]}
    provenance = dict(parent_job='617503', initial_model=str(initial), source=str(source),
                      source_sha256=source_hashes, input_stats=input_stats,
                      driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      stages=audited, evaluation=dict(full_test=True, n=8, max_response_length=8192))
    root.mkdir(parents=True, exist_ok=True)
    if args.preflight_only:
        original.write(root / 'preflight.json', provenance)
        print('PREFLIGHT PASSED: frozen source, parent model, all stage configs and datasets', flush=True)
        return
    prior = json.loads((root / 'preflight.json').read_text())
    assert prior == provenance, 'Source, input files or configuration changed after preflight'
    with (root / 'started.json').open('x') as stream:
        json.dump(dict(job_id=os.environ['SLURM_JOB_ID'], parent_job='617503'), stream)
    (root / 'wandb').mkdir(exist_ok=True)
    os.environ.update(WANDB_MODE='offline', WANDB_DIR=str(root / 'wandb'))
    current = initial
    for stage in STAGES:
        if stage != 'math':
            # Reuse the frozen export/checkpoint lifecycle with the audited command.
            frozen_builder = original.a4_command
            try:
                original.a4_command = lambda *a: audited[stage]['command']
                current = original.train(source, root, stage, current, manifest)
            finally:
                original.a4_command = frozen_builder
        name = f'{STAGES.index(stage)+1:02d}-{stage}'
        original.run_cmd([sys.executable, str(source / 'experiments/continual/a_group_four_stage_evaluate.py'),
            '--model', str(current), '--name', name, '--output-root', str(root / 'evaluation'),
            '--agent-loop-workers', '2', '--dump-generations', '--scorer',
            str(source / 'verl/utils/reward_score/feedback/__init__.py'),
            '--max-response-length', '8192', '--val-files', *manifest['validation'][stage]], source)
        metrics = root / 'evaluation' / name / '0.metrics.json'
        result = json.loads(metrics.read_text())
        assert result['evaluation_kind'] == 'test' and result['sampling_fraction'] == 1.0
        archive_generations(metrics.parent)
        original.write(root / (stage + '_complete.json'), dict(model=str(current), metrics=str(metrics), step=original.STEPS[stage]))
        summarize(original, root)
        print('BOUNDARY COMPLETE ' + stage, flush=True)
    original.write(root / 'complete.json', dict(model=str(current), job_id=os.environ['SLURM_JOB_ID']))
    print('COMPLETE: ' + str(root / 'test_results.md'), flush=True)


if __name__ == '__main__':
    main()
