"""Resume only the unscored questions from job 589465, without rollout dumps."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, default=float)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def arguments(command):
    return {arg.split('=', 1)[0].lstrip('+'): arg.split('=', 1)[1]
            for arg in command if '=' in arg}


def prepare(study, root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    evaluation = study / 'sdpo_svc/evaluation/04-code'
    rescue = evaluation / 'score_rescue_589465'
    manifest = json.loads((rescue / 'manifest.json').read_text())
    score_file = rescue / manifest['scores_file']
    payload = score_file.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == manifest['sha256']
    rows = [json.loads(line) for line in payload.splitlines()]
    assert len(rows) == 11840 and manifest['validation_shuffle'] is False
    groups = {}
    for row in rows:
        groups.setdefault(row['evaluation_question_index'], []).append(row)
    assert set(groups) == set(range(1480))
    assert all(len(v) == 8 and {r['response_index'] for r in v} == set(range(8))
               for v in groups.values())
    command = json.loads((evaluation / 'invocation.json').read_text())
    cfg = arguments(command)
    model = cfg['actor_rollout_ref.model.path']
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    files = json.loads(cfg['data.val_files'])
    expected = []
    remaining = []
    original_index = 0
    for file in files:
        prompts = pq.read_table(file, columns=['prompt', 'data_source']).to_pylist()
        wanted = []
        for local_index, row in enumerate(prompts):
            text = tokenizer.apply_chat_template(row['prompt'], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            decoded = tokenizer.decode(tokenizer.encode(text, add_special_tokens=False),
                                       skip_special_tokens=True)
            digest = hashlib.sha256(decoded.encode()).hexdigest()
            if original_index < 1480:
                assert all(r['prompt_sha256'] == digest and r['data_source'] == row['data_source']
                           for r in groups[original_index]), original_index
            else:
                wanted.append(local_index)
                expected.append(dict(evaluation_question_index=original_index,
                    prompt_sha256=digest, data_source=row['data_source']))
            original_index += 1
        if wanted:
            selected = pq.read_table(file).take(pa.array(wanted)).to_pylist()
            for record, identity in zip(selected, expected[-len(selected):], strict=True):
                record['extra_info'] = dict(record.get('extra_info') or {},
                    resume_evaluation_question_index=identity['evaluation_question_index'],
                    resume_prompt_sha256=identity['prompt_sha256'])
                remaining.append(record)
    assert original_index == 1660 and len(remaining) == 180
    assert {r['data_source'] for r in remaining} == {'livecodebench'}
    root.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(remaining), root / 'remaining.parquet')
    plan = dict(original_job=589465, completed_questions=1480, remaining_questions=180,
                preserved_samples=11840, expected_new_samples=1440, total_questions=1660,
                original_scores=str(score_file), original_scores_sha256=manifest['sha256'],
                original_model=model, original_invocation=command, original_files=files,
                expected=expected, sampling_note='New process restarts sampling RNG; original scores are unchanged')
    write_json(root / 'plan.json', plan)
    print('PREFLIGHT PASSED: all 1480 saved prompt hashes match; 180 unscored Code questions', flush=True)
    return plan


def run(study, root):
    import numpy as np
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    plan = prepare(study, root)
    journal = root / 'remaining-scores.jsonl'
    assert not journal.exists(), 'Refusing to repeat an existing resumed evaluation'
    assert not (root / 'complete.json').exists()
    original = plan['original_invocation']
    replacements = {
        'ray_kwargs.ray_init.num_cpus': '16',
        'data.val_files': json.dumps([str(root / 'remaining.parquet')]),
        'trainer.validation_dump_generations': 'False',
        'trainer.validation_data_dir': str(root / 'remaining-metrics'),
        'trainer.default_local_dir': str(root / 'runtime'),
        'custom_reward_function.path': str(Path(__file__).with_name('score_only_feedback.py')),
    }
    command = [sys.executable] + [
        arg.split('=', 1)[0] + '=' + replacements[arg.split('=', 1)[0]]
        if '=' in arg and arg.split('=', 1)[0] in replacements else arg
        for arg in original[1:]]
    write_json(root / 'invocation.json', command)
    env = dict(os.environ, SCORE_ONLY_JOURNAL=str(journal), TASK='evaluation',
               EXPERIMENT='resume-589465-score-only')
    subprocess.run(command, env=env, check=True)
    old = [json.loads(line) for line in Path(plan['original_scores']).read_text().splitlines()]
    new = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(new) == 1440
    expected = {row['evaluation_question_index']: row for row in plan['expected']}
    counts = Counter()
    for row in new:
        identity = expected[row['evaluation_question_index']]
        assert all(row[key] == identity[key] for key in ('prompt_sha256', 'data_source'))
        counts[row['evaluation_question_index']] += 1
    assert set(counts) == set(expected) and set(counts.values()) == {8}
    combined = sorted(old + new, key=lambda r: (r['evaluation_question_index'], r['response_index']))
    assert len(combined) == 13280
    target = root / 'full-scores.jsonl'
    with target.open('x') as stream:
        for row in combined:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    keys = set.intersection(*(set(row['reward_metrics']) for row in combined))
    extras = {key: [row['reward_metrics'][key] for row in combined] for key in sorted(keys)}
    sources = np.array([row['data_source'] for row in combined])
    uids = [row['uid'] for row in combined]
    metrics = RayPPOTrainer._val_metrics_update(None, sources, uids, extras, [])
    payload = dict(step=0, num_samples=13280, num_questions=1660, responses_per_question=8,
        evaluation_kind='test', sampling_fraction=1.0, metrics=metrics,
        questions_by_source=dict(Counter(row['data_source'] for row in combined[::8])),
        continuation=dict(original_job=589465, preserved_questions=1480, new_questions=180,
            score_only=True, omitted_metrics='Prediction labels were not saved for the original 185 batches; majority-vote metrics cannot be reconstructed'))
    write_json(root / 'full.metrics.json', payload)
    evaluation = study / 'sdpo_svc/evaluation/04-code'
    assert not (evaluation / '0.metrics.json').exists()
    write_json(evaluation / '0.metrics.json', payload)
    source = Path(os.environ['A4_SOURCE_ROOT'])
    manifest = json.loads((study / 'study.json').read_text())
    subprocess.run([sys.executable, str(source / 'experiments/continual/warmup_reference_nll.py'),
        '--model', plan['original_model'], '--output', str(evaluation / 'reference_nll.json'),
        '--val-files', *manifest['validation']['math']], check=True, cwd=source)
    write_json(study / 'sdpo_svc/code_complete.json', dict(model=plan['original_model'],
        metrics=str(evaluation / '0.metrics.json'), step=93, continuation_job=os.environ.get('SLURM_JOB_ID')))
    complete = dict(job_id=os.environ.get('SLURM_JOB_ID'), original_job_id='589465',
                    model=plan['original_model'], scores=str(target))
    write_json(study / 'sdpo_svc/complete.json', complete)
    write_json(root / 'complete.json', complete)
    print('COMPLETE: preserved 11840 scores + 1440 new scores; no rollout dumps', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    (prepare if args.preflight_only else run)(args.study, args.root)
