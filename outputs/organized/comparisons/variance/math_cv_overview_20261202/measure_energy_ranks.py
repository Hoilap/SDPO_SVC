"""Measure Math update energy ranks from archived spectra or original actors."""

from bisect import bisect_left
import csv
from itertools import accumulate
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
ARCHIVES = {
    668901: 'job_668901_checkpoint_geometry/step_50/matrices.jsonl',
    668980: 'math_668980_668978_geometry_20261119/668980/part_*/matrices.jsonl',
    673997: 'math_673997_geometry_20261121/cpu/matrices.jsonl',
    674056: 'job_674056_checkpoint_geometry/part_*.jsonl',
}
ACTOR_JOBS = (678254, 675297, 668478)
MANIFESTS = ('math_prefix99_controls_20261202/manifest.json', 'math_cv_668478_20261202/manifest.json')


def measure_ranks(matrix, descending_sigmas):
    energy = [float(sigma)**2 for sigma in descending_sigmas]
    cumulative = list(accumulate(energy))
    total = math.fsum(energy)
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f'Invalid update energy for {matrix}: {total}')
    probabilities = (value / total for value in energy if value > 0)
    effective_rank = math.exp(-math.fsum(p * math.log(p) for p in probabilities if p > 0))
    return dict(matrix=matrix, update_energy=total, effective_rank_energy=effective_rank, **{
        f'rank{percent}': bisect_left(cumulative, (percent / 100) * cumulative[-1]) + 1
        for percent in (90, 95, 99)
    })


def write_ranks(job, rows, output_prefix='energy_ranks'):
    assert len(rows) == len({row['matrix'] for row in rows}) == 252
    destination = ROOT / f'{output_prefix}_{job}.csv'
    temp = destination.with_suffix('.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row['matrix']))
    temp.replace(destination)
    print(f'Math energy ranks for {job}: {len(rows)} matrices', flush=True)


def archived():
    for job, pattern in ARCHIVES.items():
        rows = []
        for path in sorted(OUT.glob(pattern)):
            with path.open() as records:
                for line in records:
                    record = json.loads(line)
                    matrix = record['matrix']
                    stage = record['stages']['math'] if job == 674056 else record
                    sigmas = stage['spectrum']['singular_values']
                    assert all(a >= b >= 0 for a, b in zip(sigmas, sigmas[1:])), matrix
                    rows.append(measure_ranks(matrix, sigmas))
        write_ranks(job, rows)


def actor_matrix(matrix):
    weights, _ = BASE.get(matrix)
    trained = TRAINED[matrix]
    assert weights.shape == trained.shape and trained.dtype.name == 'float32', matrix
    return measure_ranks(matrix, SPECTRUM(trained - weights)[::-1])


def actor(job, output_prefix='energy_ranks'):
    global BASE, TRAINED, SPECTRUM

    sys.path.insert(0, str(OUT / 'math50_singular_value_distribution_20261202'))
    from measure_distribution import NumpySource, spectrum
    from spectra import raw_projections

    manifests = [json.loads((OUT / path).read_text()) for path in MANIFESTS]
    base_path, = {manifest['base'] for manifest in manifests}
    model, = [model for manifest in manifests for model in manifest['models'] if model['job_id'] == job]
    assert model['kind'] == 'actor' and model['step'] == 50
    BASE = NumpySource(base_path)
    SPECTRUM = spectrum
    print(f'Loading FP32 Math actor for {job}', flush=True)
    TRAINED = raw_projections(Path(model['path']))
    assert len(TRAINED) == 252 and TRAINED.keys() <= BASE.keys
    print(f'Loaded FP32 Math actor for {job}', flush=True)

    rows = []
    worker_count = min(int(os.environ.get('SLURM_CPUS_PER_TASK', '32')), len(os.sched_getaffinity(0)))
    with mp.get_context('fork').Pool(worker_count) as workers:
        for row in workers.imap_unordered(actor_matrix, sorted(TRAINED)):
            rows.append(row)
            if len(rows) % 36 == 0:
                print(f'{job}: {len(rows)}/252 matrices', flush=True)
    write_ranks(job, rows, output_prefix)


if __name__ == '__main__':
    if sys.argv[1:] == ['archived']:
        archived()
    else:
        output = 'effective_rank' if sys.argv[1:] == ['--effective-rank'] else 'energy_ranks'
        actor(ACTOR_JOBS[int(os.environ['SLURM_ARRAY_TASK_ID'])], output)
