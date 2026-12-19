"""Submit each authorized curriculum once, retaining individual receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
a = p.parse_args()
root = a.root.resolve()
plan = json.loads((root / 'preflight_passed.json').read_text())
assert hashlib.sha256((root / 'launch.py').read_bytes()).hexdigest() == plan['driver_sha256']
assert os.environ.get('CONDA_DEFAULT_ENV') == 'sdpo'
head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd='/share/home/dengkn/SDPO_SVC', text=True).strip()
queue = subprocess.check_output(['squeue', '-h', '-u', 'dengkn', '-o', '%i|%j|%T'], text=True)
print('QUEUE BEFORE SUBMISSION\n' + queue, flush=True)
receipts = {}
for arm in ['m10-s10', 'm50-s50']:
    marker = root / arm / 'submission.json'
    if marker.exists():
        receipts[arm] = json.loads(marker.read_text())
        print('EXISTING RECEIPT ' + json.dumps(receipts[arm]), flush=True)
        continue
    name = 'sdpo-' + arm
    matches = [line.split('|')[0] for line in queue.splitlines() if line and line.split('|')[1] == name]
    assert len(matches) <= 1, 'Multiple matching jobs: ' + name
    cmd = ['sbatch', '--parsable', '--job-name=' + name,
           '--output=' + str(root / 'logs/%j.out'), '--error=' + str(root / 'logs/%j.err'),
           '--export=ALL,SDPO_TWO_STUDY=' + str(root) + ',SDPO_TWO_ARM=' + arm, str(root / 'run.sbatch')]
    if matches:
        job_id = matches[0]
        details = subprocess.check_output(['scontrol', 'show', 'job', job_id, '-o'], text=True)
        assert 'Command=' + str(root / 'run.sbatch') in details, 'Matching name has a different launcher'
        print('RECOVERED existing job ' + job_id, flush=True)
    else:
        result = subprocess.check_output(cmd, text=True).strip()
        job_id = result.split(';')[0]
        assert job_id.isdigit(), result
        print('SBATCH ACCEPTED ' + job_id, flush=True)
    receipt = dict(job_id=job_id, name=name, arm=arm, base_model=plan['base_model'],
                   stages=plan['arms'][arm], source=str(root / 'source'),
                   stdout=str(root / f'logs/{job_id}.out'), stderr=str(root / f'logs/{job_id}.err'),
                   manager_repository_head=head,
                   launch_command=cmd, save_freq=-1, final_HF_only=True)
    with marker.open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    receipts[arm] = receipt
    print('SUBMITTED ' + json.dumps(receipt), flush=True)
(root / 'submissions.json').write_text(json.dumps(receipts, indent=2) + '\n')
