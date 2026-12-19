"""Submit each prepared arm once and persist each returned Slurm ID."""
import json
import subprocess
from launch import ROOT, ARMS, read, write

active = subprocess.check_output(['squeue', '-h', '-u', 'dengkn', '-o', '%j'], text=True).splitlines()
for arm in ARMS:
    assert (ROOT / arm / 'preflight_passed.json').exists(), arm
    assert 'align-' + arm not in active, arm
records = read(ROOT / 'submissions.json') if (ROOT / 'submissions.json').exists() else {}
for arm in ARMS:
    if arm in records:
        print('ALREADY SUBMITTED', arm, records[arm]['job_id'], flush=True)
        continue
    log = ROOT / 'logs'
    command = ['sbatch', '--parsable', '--job-name=align-' + arm,
               '--output=' + str(log / (arm + '-%j.out')),
               '--error=' + str(log / (arm + '-%j.err')),
               str(ROOT / 'run.sbatch'), arm]
    job_id = subprocess.check_output(command, text=True).strip().split(';')[0]
    assert job_id.isdigit(), job_id
    records[arm] = dict(job_id=job_id, command=command,
                        stdout=str(log / (arm + '-' + job_id + '.out')),
                        stderr=str(log / (arm + '-' + job_id + '.err')))
    write(ROOT / 'submissions.json', records)
    print('SUBMITTED', arm, job_id, flush=True)
