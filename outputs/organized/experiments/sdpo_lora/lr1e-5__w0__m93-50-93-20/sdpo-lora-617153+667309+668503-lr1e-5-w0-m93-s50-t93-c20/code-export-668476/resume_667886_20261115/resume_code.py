"""Finish job 667886's export and original full boundary evaluation, without training."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import zipfile


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def check_adapter(adapter):
    config = json.loads((adapter / 'adapter_config.json').read_text())
    assert config['r'] == 64 and config['lora_alpha'] == 128, config
    path = adapter / 'adapter_model.safetensors'
    with path.open('rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        assert 0 < length < 100_000_000
        header = json.loads(stream.read(length))
    tensors = {k: v for k, v in header.items() if k != '__metadata__'}
    offsets = sorted(v['data_offsets'] for v in tensors.values())
    assert offsets and offsets[0][0] == 0
    assert all(a[1] == b[0] for a, b in zip(offsets, offsets[1:]))
    assert offsets[-1][1] + 8 + length == path.stat().st_size
    assert all('lora_' in name for name in tensors), list(tensors)
    return dict(tensors=len(tensors), bytes=path.stat().st_size)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    source = Path(os.environ['LORA_SOURCE_ROOT']).resolve()
    study = Path(os.environ['LORA_STUDY_ROOT']).resolve()
    audit = study / 'code_finish_667886'
    root = study / 'sdpo'
    checkpoint = root / 'checkpoints/code/global_step_93'
    target = root / 'hf_models/04-code-raw'
    from experiments.continual import lora_study as original
    from experiments.continual.a_group_four_stage_restart import validate_weights
    from experiments.continual.a_group_four_stage_w0 import archive_generations

    assert Path(original.__file__).resolve().is_relative_to(source)
    manifest = json.loads((study / 'parent.json').read_text())
    assert (checkpoint.parent / 'latest_checkpointed_iteration.txt').read_text().strip() == '93'
    assert zipfile.is_zipfile(checkpoint / 'data.pt')
    for rank in range(4):
        for kind in ['model', 'extra_state']:
            assert zipfile.is_zipfile(checkpoint / 'actor' / f'{kind}_world_size_4_rank_{rank}.pt')
    adapter = check_adapter(checkpoint / 'actor/lora_adapter')
    base = Path(json.loads((root / 'tool_complete.json').read_text())['model'])
    assert base == root / 'hf_models/03-tool-raw'
    validate_weights(base)
    train = json.loads((root / 'code_train_command.json').read_text())
    assert 'trainer.total_training_steps=93' in train
    assert 'actor_rollout_ref.model.path=' + str(base) in train
    for stage in ['science', 'tool']:
        marker = json.loads((root / (stage + '_complete.json')).read_text())
        assert Path(marker['metrics']).is_file(), stage
        nll = Path(marker['metrics']).parent / 'reference_nll.json'
        assert len(json.loads(nll.read_text())['questions']) == 560, nll
    for path in manifest['validation']['code']:
        assert Path(path).is_file(), path
    hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [source / 'experiments/continual' / name for name in
                        ['lora_export.py', 'a_group_four_stage_evaluate.py',
                         'warmup_ab_evaluate.py', 'warmup_reference_nll.py']]}
    evaluator = [sys.executable, str(source / 'experiments/continual/a_group_four_stage_evaluate.py'),
                 '--model', str(target), '--name', '04-code', '--output-root', str(root / 'evaluation'),
                 '--agent-loop-workers', '2', '--dump-generations', '--scorer',
                 str(source / 'verl/utils/reward_score/feedback/__init__.py'),
                 '--val-files', *manifest['validation']['code']]
    reference = [sys.executable, str(source / 'experiments/continual/warmup_reference_nll.py'),
                 '--model', str(target), '--output', str(root / 'evaluation/04-code/reference_nll.json'),
                 '--val-files', *manifest['validation']['math']]
    preflight = dict(original_job='667886',
                     dependency=os.environ.get('LORA_FINISH_DEPENDENCY', 'unspecified'), source=str(source),
                     checkpoint=str(checkpoint), adapter=adapter, initial_model=str(base),
                     model=str(target), source_sha256=hashes, training=False,
                     checkpoint_retained=True, evaluation=evaluator, reference_nll=reference)
    write(audit / 'preflight.json', preflight)
    print('PREFLIGHT PASSED: step 93, four ranks, adapter, Tool weights, prior evaluations, inputs', flush=True)
    if args.preflight_only:
        # Export preserves the Tool tokenizer; preflight it without loading model weights or using GPUs.
        planned = list(evaluator)
        planned[planned.index('--model') + 1] = str(base)
        planned[planned.index('--output-root') + 1] = str(audit / 'preflight_evaluation')
        original.run_cmd(planned + ['--preflight-only'], source)
        probe = list(reference)
        probe[probe.index('--model') + 1] = str(base)
        original.run_cmd(probe + ['--preflight-only'], source)
        print('ALL PREFLIGHTS PASSED: no training or GPU work performed', flush=True)
        return

    assert int(os.environ['SLURM_CPUS_PER_TASK']) >= 24
    write(audit / ('started-' + os.environ['SLURM_JOB_ID'] + '.json'),
          dict(preflight, job_id=os.environ['SLURM_JOB_ID']))
    if not (root / 'code_export_complete.json').exists():
        assert not target.exists(), f'Unmarked model exists; inspect before resuming: {target}'
        temporary = target.with_name(target.name + '.export-' + os.environ['SLURM_JOB_ID'])
        assert not temporary.exists(), temporary
        original.export(source, base, checkpoint / 'actor', temporary)
        temporary.rename(target)
        write(root / 'code_export_complete.json', dict(model=str(target), step=93,
              checkpoint=str(checkpoint), checkpoint_retained=True, original_job='667886'))
    validate_weights(target)
    directory = root / 'evaluation/04-code'
    metrics = directory / '0.metrics.json'
    if not metrics.exists():
        original.run_cmd(evaluator, source)
    result = json.loads(metrics.read_text())
    import pyarrow.parquet as pq
    expected = sum(pq.read_metadata(p).num_rows for p in manifest['validation']['code'])
    assert result['num_samples'] == expected * 8, (result['num_samples'], expected)
    if (directory / '0.jsonl').exists():
        archive_generations(directory)
    archive = directory / '0.jsonl.gz'
    # Read to EOF to check gzip integrity and confirm every generated response is retained.
    with gzip.open(archive, 'rt') as stream:
        assert sum(1 for line in stream if line.strip()) == expected * 8
    nll = directory / 'reference_nll.json'
    if not nll.exists():
        original.run_cmd(reference, source)
    assert len(json.loads(nll.read_text())['questions']) == 560
    write(root / 'code_complete.json', dict(model=str(target), metrics=str(metrics), step=93))
    write(root / 'complete.json', dict(model=str(target), job_id=os.environ['SLURM_JOB_ID'],
          restarted_from_job='667886', restart_stage='code-export-and-evaluation',
          checkpoint_retained=True))
    print('COMPLETE: Code export, full test, archived generations, reference NLL; checkpoint retained', flush=True)


if __name__ == '__main__':
    main()
