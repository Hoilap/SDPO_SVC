"""Evaluate Science alignment checkpoints with the shared full-test runtime."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys


def read_json(path):
    return json.loads(path.read_text())


def publish_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def evaluate(dest, plan, name, *, check_only=False):
    output_root = dest.parent.parent
    runtime = output_root / 'science10_alignment_rerun_20261129/sdpo_lr1e6/source'
    shared = output_root / 'math_science_cross_20261129'
    val_files = read_json(shared / 'inputs.json')['eval_files']
    counts = {'aime24': 30, 'aime25': 30, 'math500': 500, 'sciknoweval': 434, 'gpqa': 198}
    if plan['test_questions'] != sum(counts.values()):
        raise ValueError(f'{dest}: expected {sum(counts.values())} test questions')

    scorer = shared / 'eval_score.py'
    command = [sys.executable, str(Path(__file__).with_name('warmup_ab_evaluate.py')),
               '--name', name, '--scorer', str(scorer), '--agent-loop-workers', '2',
               '--validation-reward-workers', '4', '--slurm-resources', '--val-files', *val_files]
    env = dict(os.environ, PYTHONPATH=str(runtime), PYTHONDONTWRITEBYTECODE='1')
    if check_only:
        check_root = dest / 'evaluation_config_check'
        subprocess.run([*command, '--model', plan['initial_model'], '--output-root',
                        str(check_root), '--check-config-only'],
                       cwd=runtime, env=env, check=True)
        if read_json(check_root / 'plan.json')[0]['counts'] != counts:
            raise ValueError(f'{dest}: evaluation configuration uses the wrong test set')
        return

    completed = dest / 'complete.json'
    with (dest / '.evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if completed.is_file():
            print(f'ALREADY EVALUATED {dest.name}', flush=True)
            return
        training = read_json(dest / 'training_complete.json')
        if training['saves'] != plan['saves']:
            raise ValueError(f'{dest}: wrong checkpoint steps {training["saves"]}')

        job_id = os.environ['SLURM_JOB_ID']
        attempt = dest / 'evaluation_attempts' / job_id
        attempt.mkdir(parents=True, exist_ok=False)
        print(f'EVALUATE CHECKPOINT {training["model"]}', flush=True)
        subprocess.run([*command, '--model', training['model'], '--output-root', str(attempt)],
                       cwd=runtime, env=env, check=True)

        metrics = read_json(attempt / name / '0.metrics.json')
        expected = {'num_questions': sum(counts.values()), 'num_samples': sum(counts.values()) * 8,
                    'responses_per_question': 8, 'questions_by_source': counts,
                    'evaluation_kind': 'test', 'sampling_fraction': 1.0}
        if any(metrics.get(key) != value for key, value in expected.items()):
            raise ValueError(f'{attempt}: evaluation did not cover the complete test set')

        evaluation = dest / 'evaluation'
        (evaluation / name).mkdir(parents=True, exist_ok=True)
        publish_json(evaluation / 'plan.json', read_json(attempt / 'plan.json'))
        for filename in ('invocation.json', '0.metrics.json'):
            publish_json(evaluation / name / filename, read_json(attempt / name / filename))
        publish_json(completed, {'job_id': read_json(dest / 'started.json')['job_id'],
                                 'evaluation_job_id': job_id, 'model': training['model']})
