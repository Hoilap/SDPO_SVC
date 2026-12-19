"""Read existing manager spectra and emit compact, validated per-matrix energies."""
import hashlib
import json
import math
from pathlib import Path
import sys

REPO = Path('/share/home/dengkn/SDPO_SVC')
OUT = REPO / 'outputs'
BASE = '/share/home/dengkn/model/Qwen3-4B-Instruct-2507'
EXPECTED = {f'model.layers.{i}.{module}.{proj}_proj.weight'
            for i in range(36)
            for module, projections in [('self_attn', 'q k v o'), ('mlp', 'gate up down')]
            for proj in projections.split()}
results = []


def read(path):
    return json.loads(path.read_text())


def rows_from(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def energies(name, spectrum):
    from rank_metrics import rank_metrics
    result=rank_metrics(spectrum['singular_values'],spectrum['shape'])
    assert result['rank_slots']==min(spectrum['shape'])==spectrum['rank_slots']
    return dict(matrix=name,**result)


def save(job, step, spectra, paths, trained, dtype=None):
    assert len(spectra) == 252 and set(spectra) == EXPECTED
    rows = [energies(n, spectra[n]) for n in sorted(spectra)]
    sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    results.append(dict(job=str(job), step=step, base=BASE, trained=trained,
                        storage_dtype=dtype, source_sha256=sources, matrices=rows))
    print(f'Collected {job}-{step}: {len(rows)} matrices', file=sys.stderr, flush=True)


def delta(job, step, path):
    data = read(path)
    assert data['base'] == BASE and data['method'] == 'exact_fp32_svdvals'
    save(job, step, data['matrices'], [path], data['trained'], data.get('storage_dtype'))


if sys.argv[1:] == ['--seq-only']:
    delta(675297, 50, OUT / 'top1_matrix_mean_20261127/seq675297_delta_spectrum.json')
    print(json.dumps(dict(base=BASE, results=results), allow_nan=False))
    sys.exit(0)


for step, subdir in [(10, 'parallel_cpu/step_10'), (20, 'step_20'),
                      (30, 'parallel_cpu/step_30'), (40, 'parallel_cpu/step_40'), (50, 'step_50')]:
    root = OUT / 'job_668901_checkpoint_geometry' / subdir
    meta = read(root / 'metadata.json')
    assert meta['base'] == BASE and meta['job'] == 668901 and meta['step'] == step
    assert meta['delta_method'] == 'exact_fp32_svdvals'
    records = rows_from(root / 'matrices.jsonl')
    assert len(records) == 252
    save(668901, step, {r['matrix']: r['spectrum'] for r in records},
         [root / 'metadata.json', root / 'matrices.jsonl'], meta['checkpoint'], meta['checkpoint_dtype'])

root = OUT / 'math_669355_geometry_20261125'
records = []
paths = sorted((root / 'parts').glob('part-*.json'))
assert len(paths) == 16
for index, path in enumerate(paths):
    data = read(path)
    assert data['part'] == index and data['cache']['base'] == BASE
    records.extend(data['matrices'])
assert len(records) == 252
metadata = read(root / 'metrics.json')
assert metadata['base'] == BASE and metadata['training_job'] == 669355
for step in (10, 20, 30, 40, 50):
    save(669355, step, {r['matrix']: r['steps'][str(step)]['spectrum'] for r in records},
         paths + [root / 'metrics.json'], metadata['models'][str(step)], 'BF16')

root = OUT / 'reward_granularity'
for job, step, path in [
    (122088, 93, root / 'grpo_122088_math_spectrum/grpo_math.json'),
    (579948, 93, root / 'full_math_579948_20261111/sequence_js/spectra/dense_579948_math.json'),
    (623736, 93, root / 'full_math_579948_20261111/sequence_js/spectra/sequence_math.json'),
    (667321, 93, OUT / 'opsd_math/study-20261113/run/spectra/opsd_math.json'),
    (668478, 50, root / 'math_abs_advantage_w0_20261114/analysis_668478_r64/delta_spectrum.json'),
]:
    delta(job, step, path)

root = OUT / 'math_673997_geometry_20261121/cpu'
meta = read(root / 'summary.json')['metadata']
assert meta['base'] == BASE and meta['step'] == 50 and meta['delta_method'] == 'exact_fp32_svdvals'
records = rows_from(root / 'matrices.jsonl')
assert len(records) == 252
save(673997, 50, {r['matrix']: r['spectrum'] for r in records},
     [root / 'summary.json', root / 'matrices.jsonl'], meta['trained'])

root = OUT / 'job_674056_checkpoint_geometry'
meta = read(root / 'manifest.json')
assert meta['base'] == BASE and meta['job_id'] == 674056
paths = sorted(root.glob('part_*.jsonl'))
assert len(paths) == 32
records = [r for p in paths for r in rows_from(p)]
assert len(records) == 252
save(674056, 10, {r['matrix']: r['stages']['math']['spectrum'] for r in records},
     paths + [root / 'manifest.json'], meta['models']['math']['path'])

delta(675297,50,OUT/'top1_matrix_mean_20261127/seq675297_delta_spectrum.json')
for job,step,folder in [(668980,50,'math_668980_668978_geometry_20261119'),(668978,10,'math_668980_668978_geometry_20261119'),(674031,50,'math_674031_geometry')]:
    paths=sorted((OUT/folder/str(job)).glob('part_*/matrices.jsonl'))
    records=[r for p in paths for r in rows_from(p)]
    meta=read(paths[0].parent/'metadata.json')
    assert meta['base']==BASE
    save(job,step,{r['matrix']:r['spectrum'] for r in records},paths,meta['trained'])
print(json.dumps(dict(base=BASE, results=results), allow_nan=False))
