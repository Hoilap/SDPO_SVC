import json,csv,math,hashlib,zipfile
from pathlib import Path
p=Path('.');config=json.loads((p/'manifest.json').read_text())
rows=[json.loads(line) for part in range(16) for line in (p/f'hf-part-{part}.jsonl').read_text().splitlines()]
rows.extend(map(json.loads,(p/'fp32.jsonl').read_text().splitlines()))
assert len(rows)==len({(r['checkpoint'],r['precision'],r['matrix']) for r in rows})==756
assert sum(r.get('precision_pair_exact',False) for r in rows)==252
summary=[];flat=[];by_projection=[]
for model in config['models']:
 for precision in model['precisions']:
  selected=[r for r in rows if r['checkpoint']==model['checkpoint'] and r['precision']==precision];assert len(selected)==252
  def aggregate(xs):
   assert all(r['metrics']['R_free'] is not None for r in xs)
   return dict(matrix_count=len(xs),R_free_mean=math.fsum(r['metrics']['R_free'] for r in xs)/len(xs),R_free_energy_mean=math.fsum(r['metrics']['R_free_energy'] for r in xs)/len(xs),tail_energy_fraction_pooled=math.fsum(r['metrics']['free_energy'] for r in xs)/math.fsum(r['metrics']['delta_energy'] for r in xs))
  info=dict(checkpoint=model['checkpoint'],method=model['method'],step=model['step'],precision=precision)
  summary.append(dict(**info,**aggregate(selected)))
  for row in selected:
   flat.append(dict(**info,matrix=row['matrix'],**{k:v for k,v in row['metrics'].items() if k!='free_singular_values'}))
  for proj in ['q','k','v','o','gate','up','down']:
   by_projection.append(dict(**info,projection=proj,**aggregate([r for r in selected if r['matrix'].split('.')[-2]==proj+'_proj'])))
for name,records in [('summary.csv',summary),('per_matrix.csv',flat),('by_projection.csv',by_projection)]:
 with (p/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
(p/'results.json').write_text(json.dumps(dict(manifest=config,definition='sigma-entropy effective rank of complete free-coordinate block divided by min(m,n)-k; no singular-value cutoff',aggregation='unweighted mean of per-matrix R_free; pooled free energy fraction',summary=summary,matrices=rows),indent=2)+'\n')
validation=json.loads((p/'validation.json').read_text());assert validation['max_ratio_error']<1e-8
files=['results.json','summary.csv','per_matrix.csv','by_projection.csv','manifest.json','validation.json','hf.py','fp32.py','collect.py','free_metrics.py','validate.py','measure_base_tail_energy.py','measure_equal_step_geometry.py','hf.sbatch','fp32.sbatch','postprocess.sbatch','fp32_provenance.json']
(p/'verification.json').write_text(json.dumps(dict(matrix_precision_records=756,FP32_to_BF16_exact_pairs=252,validation=validation,sha256={f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in files}),indent=2)+'\n')
with zipfile.ZipFile(p/'r_free_extra.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for f in files+['verification.json']:z.write(p/f,arcname=f)
print(json.dumps(summary,indent=2),flush=True)
