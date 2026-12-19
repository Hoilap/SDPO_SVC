import csv,hashlib,json,math,zipfile
from pathlib import Path
p=Path(__file__).resolve().parent;d=json.loads((p/'results.json').read_text())
assert len(d['results'])==50 and len(d['matrices'])==12600 and len(d['spectra_index'])==2520
assert d['max_A64_crosscheck_absolute_error']<1e-10
for arm in d['manifest']['models']:
 for r in d['manifest']['lengths']:
  rows=[t for t in d['matrices'] if t['model']==arm['id'] and t['r']==r]
  assert len(rows)==len({t['matrix'] for t in rows})==252
  result=next(t for t in d['results'] if t['model']==arm['id'] and t['r']==r)
  assert math.isclose(math.fsum(t['full_nss'] for t in rows)/252,result['full_nss_mean'],rel_tol=1e-13)
  pooled=math.sqrt(math.fsum(t['spectral_change_sq'] for t in rows)/math.fsum(t['base_energy'] for t in rows))
  assert math.isclose(pooled,result['full_nss_pooled'],rel_tol=1e-13)
  assert all(0<=t['full_nss']<=r*(1+1e-7)+1e-12 for t in rows)
validation=json.loads((p/'validation.json').read_text())
assert validation['scaling_invariance'] and validation['max_direct_svd_absolute_error']<1e-10
files=['results.json','summary.csv','per_matrix.csv','spectra_index.csv','full_spectrum_curves.png','full_spectrum_curves.pdf','validation.json','manifest.json','measure_equal_step_full_spectrum.py','measure_equal_step_geometry.py','plot_results.py','verify_results.py','validate.py','run.sbatch','postprocess.sbatch']
v=dict(models=10,matrices=2520,probe_records=12600,max_A64_crosscheck_absolute_error=d['max_A64_crosscheck_absolute_error'],max_direct_svd_absolute_error=validation['max_direct_svd_absolute_error'],raw_spectra_directory=str(p/'spectra'),sha256={name:hashlib.sha256((p/name).read_bytes()).hexdigest() for name in files})
(p/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
with zipfile.ZipFile(p/'full_spectrum_results.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for name in files+['verification.json']:z.write(p/name,arcname=name)
print(json.dumps(v,indent=2))
