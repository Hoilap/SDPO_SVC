"""Validate four complete analyses and export the requested metrics."""
import csv
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
rows = []
reference_names = None
for step in [10, 33, 66, 93]:
    result = json.loads((root / f'step_{step}/summary.json').read_text())
    metadata, metrics = result['metadata'], result['aggregate']
    names = metadata['matrix_names']
    if reference_names is None:
        reference_names = names
    assert names == reference_names and len(names) == 252
    records = [json.loads(x) for x in (root / f'step_{step}/matrices.jsonl').read_text().splitlines()]
    assert len(records) == len(names) and {x['matrix'] for x in records} == set(names)
    assert metrics['matrix_count'] == len(names)
    for row in records:
        singular = row['spectrum']['singular_values']
        assert len(singular) == min(row['spectrum']['shape'])
        assert all(math.isfinite(v) and v >= 0 for v in singular)
        assert all(a >= b for a, b in zip(singular, singular[1:]))
    assert 0 <= metrics['bottom50pct_energy_fraction'] <= 1
    assert 0 <= metrics['top1pct_energy_fraction'] <= 1
    assert 0 <= metrics['mean_max_principal_angle_deg'] <= metrics['max_principal_angle_deg'] <= 90
    rows.append(dict(step=step, bottom50_frobenius_norm=metrics['bottom50pct_norm'],
        E_bottom50=metrics['bottom50pct_energy_fraction'], top1_frobenius_norm=metrics['top1pct_norm'],
        E_top1=metrics['top1pct_energy_fraction'], pooled_nss=metrics['pooled_nss'],
        mean_matrix_nss=metrics['mean_matrix_nss'],
        mean_max_principal_angle_deg=metrics['mean_max_principal_angle_deg'],
        global_max_principal_angle_deg=metrics['max_principal_angle_deg']))
result = dict(base=metadata['base'], models={str(s): str(root / f'step_{s}/summary.json') for s in [10,33,66,93]},
    definitions=dict(scope='252 attention/MLP q,k,v,o,gate,up,down projection matrices; embeddings, lm_head and norms excluded',
      delta='W_checkpoint - W_Science_start; exact FP32 SVD',
      bottom50='Smallest floor(min(m,n)/2) singular values of delta W, per matrix',
      top1='Largest ceil(min(m,n)/100) singular values of delta W, per matrix',
      component_norm='sqrt(sum of selected squared singular values over all matrices)',
      E='sum of selected squared singular values / sum of all squared singular values of delta W',
      pooled_nss='sqrt(sum ||sigma(W_checkpoint)-sigma(W_base)||_2^2 / sum ||sigma(W_base)||_2^2)',
      mean_matrix_nss='Arithmetic mean of per-matrix ||sigma(W_checkpoint)-sigma(W_base)||_2 / ||sigma(W_base)||_2',
      angles='Maximum principal angle between top-64 left singular subspaces of W itself, in degrees; arithmetic mean and maximum over matrices',
      geometry_method='FP64 smaller-Gram eigendecomposition'), rows=rows)
(root / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
with (root / 'metrics.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows, indent=2))
