import csv,hashlib,json,math,zipfile
from pathlib import Path
p=Path(__file__).resolve().parent;d=json.loads((p/'results.json').read_text())
assert len(d['matrices'])==2520 and len(d['results'])==50 and len(d['actual'])==10
ident=json.loads((p/'identities.json').read_text())
zero_count=0;undefined=0
for row in d['matrices']:
 ref=ident[row['model']][row['matrix']]
 assert all(row[key]==ref[key] for key in ['base_sha256','target_sha256','shape'])
 m,n=row['shape'];assert row['structural_zero']==(m<=n)
 for probe in row['probes']:
  if row['structural_zero']:assert probe['D']==0 and not probe['rank_deficient'];zero_count+=1
  elif probe['D'] is None:assert probe['rank_deficient'];undefined+=1
  else:assert 0<=probe['D']<=math.sqrt(min(n,m-n)/n)+1e-7
for result in d['results']:
 selected=[r for r in d['matrices'] if r['model']==result['model']]
 assert len(selected)==len({r['matrix'] for r in selected})==252
 assert result['structural_zero_matrices']==144 and result['informative_matrices']==108
assert zero_count==10*144*5
assert len(list(csv.DictReader((p/'per_matrix.csv').open())))==12600
assert len(list(csv.DictReader((p/'by_projection.csv').open())))==350
validation=json.loads((p/'validation.json').read_text())
assert validation['scale_invariance'] and validation['wide_and_square_structural_zero_verified']
assert validation['max_absolute_error']<1e-8
files=['results.json','summary.csv','actual.csv','per_matrix.csv','by_projection.csv','comparison.csv','full_geometry_curves.png','full_geometry_curves.pdf','validation.json','manifest.json','identities.json','measure_equal_step_full_left.py','measure_equal_step_geometry.py','plot_results.py','verify_results.py','validate.py','run.sbatch','postprocess.sbatch']
v=dict(models=10,matrices=2520,probe_records=12600,structurally_zero_probe_records=zero_count,undefined_probe_records=undefined,
 definition='Full thin-SVD left column spaces; tall informative mean and all-matrix mean separate',max_direct_QR_absolute_error=validation['max_absolute_error'],
 sha256={name:hashlib.sha256((p/name).read_bytes()).hexdigest() for name in files})
(p/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
with zipfile.ZipFile(p/'full_left_results.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for name in files+['verification.json']:z.write(p/name,arcname=name)
 z.write(p.parent/'equal_step_full_spectrum_20261126/full_spectrum_results.zip',arcname='full_spectrum_results.zip')
print(json.dumps(v,indent=2))
