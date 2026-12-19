import json, math, sys, time, subprocess
from pathlib import Path
root=Path(__file__).parent
job=json.loads((root/"submission.json").read_text())["job_id"]
geometry_path = root / 'geometry/summary.json'
delta_path = root / 'delta_spectrum.json'
for _ in range(120):
    geometry_log = root / 'geometry/matrices.jsonl'
    count = len(geometry_log.read_text().splitlines()) if geometry_log.exists() else 0
    delta_log = root / f'{job}_1.out'
    delta_count = delta_log.read_text().count(': tail_norm=') if delta_log.exists() else 0
    print(f'Geometry {count}/252; delta spectrum {delta_count}/252', file=sys.stderr, flush=True)
    if geometry_path.exists() and delta_path.exists():
        try:
            geometry = json.loads(geometry_path.read_text())
            delta = json.loads(delta_path.read_text())
            break
        except json.JSONDecodeError:
            pass
    status = subprocess.check_output(['sacct', '-j', job, '--noheader', '--format=JobID,State', '-P'], text=True)
    if any(s in status for s in ['FAILED', 'TIMEOUT', 'CANCELLED', 'OUT_OF_MEMORY', 'NODE_FAIL']):
        raise RuntimeError(status)
    time.sleep(30)
else:
    raise TimeoutError('Analysis is not finished')

label, g = next(iter(geometry['models'].items()))
metadata = geometry['metadata']
model = metadata['models'][label]
assert metadata['rank'] == 64
assert model['base'] == delta['base'] and model['trained'] == delta['trained']
assert delta['method'] == 'exact_fp32_svdvals'
assert set(metadata['matrix_names']) == set(delta['matrices'])
assert g['matrix_count'] == len(delta['matrices']) == 252
records = [json.loads(line) for line in (root / 'geometry/matrices.jsonl').read_text().splitlines()]
assert len(records) == 252 and all(r['model'] == label for r in records)
pooled = math.sqrt(math.fsum(r['spectral_change_sq'] for r in records) /
                   math.fsum(r['base_energy'] for r in records))
assert math.isclose(pooled, g['pooled_nss'], rel_tol=1e-10)
assert math.isclose(math.fsum(r['nss'] for r in records)/252, g['per_matrix_nss']['mean'], rel_tol=1e-10)
total = tail = head = 0.0
for row in delta['matrices'].values():
    values = row['singular_values']
    assert len(values) == row['rank_slots']
    assert all(math.isfinite(v) and v >= 0 for v in values)
    assert all(a >= b for a,b in zip(values,values[1:]))
    total += math.fsum(v*v for v in values)
    tail += math.fsum(v*v for v in values[-(len(values)//2):])
    head += math.fsum(v*v for v in values[:math.ceil(len(values)/100)])
assert math.isclose(tail/total, delta['aggregate']['tail_energy_fraction'], rel_tol=1e-9)

metrics=dict(pooled_nss=g['pooled_nss'],mean_matrix_nss=g['per_matrix_nss']['mean'],mean_max_principal_angle_deg=g['max_principal_angle_deg']['mean'],global_max_principal_angle_deg=g['max_principal_angle_deg']['max'],bottom50_energy_fraction=tail/total,top1_energy_fraction=head/total,bottom50_energy_pct=100*tail/total,top1_energy_pct=100*head/total)
result=dict(training_job=579948,transformation="SVC",analysis_job=job,step=93,base=delta['base'],trained=delta['trained'],matrix_count=252,rank=64,metrics=metrics)
(root/'requested_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
