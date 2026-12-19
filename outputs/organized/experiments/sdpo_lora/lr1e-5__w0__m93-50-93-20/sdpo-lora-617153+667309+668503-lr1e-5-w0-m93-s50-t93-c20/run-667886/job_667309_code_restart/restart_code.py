"""Restart only job 667309's Code stage using its frozen training functions."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    from data.preflight_rl_dataset import validate_group
    from experiments.continual import lora_study as original
    from experiments.continual.a_group_four_stage_restart import validate_weights

    source = Path(os.environ['LORA_SOURCE_ROOT']).resolve()
    study = Path(os.environ['LORA_STUDY_ROOT']).resolve()
    root = study / 'sdpo'
    audit = study / 'code_restart_667309'
    assert Path(original.__file__).resolve().is_relative_to(source)
    manifest = json.loads((study / 'parent.json').read_text())
    marker = json.loads((root / 'tool_complete.json').read_text())
    model = Path(marker['model'])
    assert model == root / 'hf_models/03-tool-raw'
    assert Path(marker['metrics']).is_file()
    assert not (root / 'code_complete.json').exists()
    assert not (root / 'complete.json').exists()
    assert not (root / 'hf_models/04-code-raw').exists()
    checkpoint = root / 'checkpoints/code'
    assert not checkpoint.exists() or not any(checkpoint.iterdir())
    validate_weights(model)
    command = original.a4_command(source, root, 'code', model, manifest)
    previous = json.loads((root / 'code_train_command.json').read_text())
    assert command == previous, 'Restart command differs from job 667309'
    for kind, paths in [('train', manifest['train']['code']),
                        ('valid/test', manifest['validation']['code'])]:
        validate_group('Code ' + kind, [Path(p) for p in paths])
    audit.mkdir(exist_ok=True)
    probe = audit / 'storage_probe.tmp'
    try:
        with probe.open('xb') as stream:
            stream.write(b'\0' * (1024 * 1024))
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        probe.unlink(missing_ok=True)
    original.write(audit / 'preflight.json', dict(
        original_job='667309', source=str(source), initial_model=str(model),
        command_matches_original=True, command=command,
        deleted_file='/share/home/dengkn/SDPO_SVC/outputs/sdpo_cl_no_warmup/'
                     'study-20261021-offline/runs/246957/evaluation/test/'
                     'SDPO-CL-04-code/0.jsonl'))
    print('PREFLIGHT PASSED: Tool weights, datasets, identical Code command, storage', flush=True)
    if args.preflight_only:
        return
    with (audit / 'started.json').open('x') as stream:
        json.dump(dict(job_id=os.environ['SLURM_JOB_ID'], original_job='667309'), stream)
    os.environ.update(WANDB_MODE='offline', WANDB_DIR=str(root / 'wandb'))
    current = original.train(source, root, 'code', model, manifest)
    original.boundary(source, root, 'code', current, manifest)
    original.write(root / 'complete.json', dict(
        model=str(current), job_id=os.environ['SLURM_JOB_ID'],
        restarted_from_job='667309', restart_stage='code'))
    print('COMPLETE: Code training and full boundary evaluation', flush=True)


if __name__ == '__main__':
    main()
