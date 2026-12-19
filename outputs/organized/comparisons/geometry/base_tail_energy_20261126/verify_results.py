"""Validate full matrix coverage, aggregation, precision and independent checks."""
import csv
import hashlib
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
data = json.loads((root / 'results.json').read_text())
manifest = data['manifest']
assert manifest['protection'] == data['protection'] == .99
assert len(manifest['models']) == len(data['results']) == 17
assert len(data['matrices']) == 17 * 252
by_checkpoint = {r['checkpoint']: r for r in data['results']}
identities = {}
for model in manifest['models']:
    checkpoint = model['checkpoint']
    rows = [r for r in data['matrices'] if r['checkpoint'] == checkpoint]
    assert len(rows) == len({r['matrix'] for r in rows}) == 252
    for row in rows:
        assert row['k'] == math.floor(.99 * min(row['shape']))
        assert 0 <= row['tail_energy'] <= row['delta_energy'] * (1 + 1e-8)
        identity = (row['base_sha256'], tuple(row['shape']), row['k'])
        assert identities.setdefault(row['matrix'], identity) == identity
    total = math.fsum(r['delta_energy'] for r in rows)
    tail = math.fsum(r['tail_energy'] for r in rows)
    assert total > 0
    result = by_checkpoint[checkpoint]
    assert math.isclose(total, result['delta_energy'], rel_tol=1e-14)
    assert math.isclose(tail, result['tail_energy'], rel_tol=1e-14)
    assert math.isclose(tail / total, result['tail_energy_fraction'], rel_tol=1e-14)
assert len(identities) == 252
for group, count in [('layer', 36), ('projection', 7)]:
    grouped = list(csv.DictReader((root / f'by_{group}.csv').open()))
    assert len(grouped) == 17 * count
    for checkpoint, result in by_checkpoint.items():
        selected = [r for r in grouped if r['checkpoint'] == checkpoint]
        assert len(selected) == count
        assert sum(int(r['matrix_count']) for r in selected) == 252
        for key in ['delta_energy', 'tail_energy']:
            assert math.isclose(math.fsum(float(r[key]) for r in selected), result[key], rel_tol=1e-13)
old = json.loads((root.parent / 'math_669355_geometry_20261125/metrics.json').read_text())
assert old['base'] == manifest['base']
relative_errors = {}
models = {r['checkpoint']: r for r in manifest['models']}
for result in old['results']:
    checkpoint = f"669355-{result['step']}"
    assert old['models'][str(result['step'])] == models[checkpoint]['path']
    prior = result['bottom50_frobenius_norm'] ** 2 / result['bottom50_energy_fraction']
    actual = by_checkpoint[checkpoint]['delta_energy']
    relative_errors[checkpoint] = abs(actual / prior - 1)
    assert relative_errors[checkpoint] < 5e-5
real_checks = json.loads((root / 'validation_real.json').read_text())
assert len(real_checks) == 2 and max(r['absolute_error'] for r in real_checks) < 1e-12
verification = dict(checkpoints=17, matrices_per_checkpoint=252, total_records=4284,
                    all_aggregations_verified=True, base_identity_verified_across_checkpoints=True,
                    max_basis_orthogonality_error=max(r['basis_orthogonality_error'] for r in data['matrices']),
                    max_direct_svd_energy_fraction_error=max(r['absolute_error'] for r in real_checks),
                    prior_delta_energy_relative_errors=relative_errors,
                    sha256={name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                            for name in ['results.json','results.csv','per_matrix.csv','by_layer.csv','by_projection.csv','measure_base_tail_energy.py']})
assert verification['max_basis_orthogonality_error'] < 1e-8
(root / 'verification.json').write_text(json.dumps(verification, indent=2)+'\n')
print(json.dumps(verification,indent=2))
