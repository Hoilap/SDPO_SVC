import csv,json,math,hashlib,zipfile
from pathlib import Path
from audit_saved_delta import audit
p=Path(__file__).resolve().parent
saved_delta_audit=audit()
rows=[json.loads(line) for part in range(16) for line in (p/f'part-{part}.jsonl').read_text().splitlines()]
assert len(rows)==len({r['matrix'] for r in rows})==252
summary=[];flat=[]
for dtype in ['FP32','BF16']:
 vals=[r[dtype]['R_free'] for r in rows if r[dtype]['R_free'] is not None]
 summary.append(dict(tail_energy_fraction_pooled=math.fsum(r[dtype]['free_energy'] for r in rows)/math.fsum(r[dtype]['delta_energy'] for r in rows),checkpoint=674031,step=50,precision=dtype,reference='initial base; fixed 99% protected basis',matrix_count=252,valid_matrices=len(vals),R_free_mean=math.fsum(vals)/len(vals),R_free_energy_mean=math.fsum(r[dtype]['R_free_energy'] for r in rows if r[dtype]['R_free'] is not None)/len(vals),gaussian_R_free_mean=math.fsum(r['gaussian_R_free'] for r in rows)/252))
 for row in rows:
  q=row[dtype];assert q['free_rank_slots'] in [11,26]
  if q['R_free'] is not None:assert 0<q['R_free']<=1+1e-8
  flat.append(dict(matrix=row['matrix'],precision=dtype,gaussian_R_free=row['gaussian_R_free'],**{k:v for k,v in q.items() if k!='free_singular_values'}))
for name,records in [('summary.csv',summary),('per_matrix.csv',flat)]:
 with (p/name).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
(p/'results.json').write_text(json.dumps(dict(definition='Entropy of free-block singular values divided by free rank capacity; complete long-side null space retained',reference='initial base',scope='SST Math50 cumulative update; not per-refresh-block optimizer increments',summary=summary,matrices=rows),indent=2)+'\n')
validation=json.loads((p/'validation.json').read_text());assert validation['max_ratio_error']<1e-8
files=['results.json','summary.csv','per_matrix.csv','validation.json','compute.py','free_metrics.py','export_fp32.py','collect.py','audit_saved_delta.py','saved_delta_rank_audit.json','measure_base_tail_energy.py','measure_equal_step_geometry.py','export.sbatch','run.sbatch','postprocess.sbatch']
v=dict(matrices=252,precision_pairs=2,validation=validation,sha256={f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in files})
(p/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
with zipfile.ZipFile(p/'r_free_results.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for f in files+['verification.json']:z.write(p/f,arcname=f)
print(json.dumps(summary,indent=2),flush=True)
