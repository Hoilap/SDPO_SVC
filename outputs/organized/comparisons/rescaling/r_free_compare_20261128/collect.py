import csv,json,math,hashlib,zipfile
from pathlib import Path
p=Path('.');manifest=json.loads((p/'manifest.json').read_text())
rows=[json.loads(line) for part in range(16) for line in (p/f'part-{part}.jsonl').read_text().splitlines()]
assert len(rows)==len({(r['checkpoint'],r['matrix']) for r in rows})==756
assert all(r['precision_pair_exact'] for r in rows)
summary=[];flat=[];by_projection=[]
for m in manifest['models']:
 selected=[r for r in rows if r['checkpoint']==m['checkpoint']];assert len(selected)==252
 for dtype in ['FP32','BF16']:
  def aggregate(xs):
   assert all(x[dtype]['R_free'] is not None for x in xs)
   n=len(xs)
   return dict(matrix_count=n,R_free_mean=math.fsum(x[dtype]['R_free'] for x in xs)/n,R_free_energy_mean=math.fsum(x[dtype]['R_free_energy'] for x in xs)/n,tail_energy_fraction_pooled=math.fsum(x[dtype]['free_energy'] for x in xs)/math.fsum(x[dtype]['delta_energy'] for x in xs),gaussian_R_free_mean=math.fsum(x['gaussian_R_free'] for x in xs)/n)
  summary.append(dict(checkpoint=m['checkpoint'],method=m['method'],step=50,precision=dtype,**aggregate(selected)))
  for row in selected:flat.append(dict(checkpoint=row['checkpoint'],method=row['method'],matrix=row['matrix'],precision=dtype,**{k:v for k,v in row[dtype].items() if k!='free_singular_values'}))
  for proj in ['q','k','v','o','gate','up','down']:
   by_projection.append(dict(checkpoint=m['checkpoint'],method=m['method'],precision=dtype,projection=proj,**aggregate([r for r in selected if r['matrix'].split('.')[-2]==proj+'_proj'])))
for name,records in [('summary.csv',summary),('per_matrix.csv',flat),('by_projection.csv',by_projection)]:
 with (p/name).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
(p/'results.json').write_text(json.dumps(dict(manifest=manifest,definition='sigma-entropy effective rank of complete free-coordinate block divided by min(m,n)-k; no singular-value cutoff',aggregation='unweighted mean of per-matrix R_free; pooled energy fraction',summary=summary,matrices=rows),indent=2)+'\n')
validation=json.loads((p/'validation.json').read_text());assert validation['max_ratio_error']<1e-8
files=['results.json','summary.csv','per_matrix.csv','by_projection.csv','manifest.json','validation.json','compute.py','free_metrics.py','export_fp32.py','collect.py','validate.py','measure_base_tail_energy.py','measure_equal_step_geometry.py','export.sbatch','run.sbatch','postprocess.sbatch']
v=dict(matrix_checkpoint_pairs=756,precision_pairs_exact=756,validation=validation,sha256={f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in files})
(p/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
with zipfile.ZipFile(p/'r_free_compare.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for f in files+['verification.json']:z.write(p/f,arcname=f)
print(json.dumps(summary,indent=2),flush=True)
