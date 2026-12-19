"""Check coverage, Math lineage identity and all reported aggregations."""
import csv,hashlib,json,math,zipfile
from pathlib import Path
p=Path(__file__).resolve().parent
d=json.loads((p/'results.json').read_text());m=d['manifest'];rows=d['matrices']
assert len(m['models'])==10 and len(rows)==2520 and len(d['results'])==50
old=json.loads((p.parent/'base_tail_energy_20261126/results.json').read_text())
old_id={'668978':'668978-10','674056':'674056-10','575705':'575705','668499':'668499','668980':'668980-50','669355':'669355-50','675297':'675297-50','674031':'674031','673997':'673997-50','668478':'668478'}
old_hash={(r['checkpoint'],r['matrix']):r['target_sha256'] for r in old['matrices']}
assert len(list(csv.DictReader((p/'per_matrix.csv').open())))==12600
assert len(list(csv.DictReader((p/'by_layer.csv').open())))==10*5*36
assert len(list(csv.DictReader((p/'by_projection.csv').open())))==10*5*7
identity_checks=0;angle_errors=[];diagnostics=[]
for arm in m['models']:
 selected=[r for r in rows if r['model']==arm['id']]
 assert len(selected)==len({r['matrix'] for r in selected})==252
 for row in selected:
  assert row['k']==64 and len(row['probes'])==5 and row['base_energy']>0 and row['delta_energy']>0
  assert row['base_sha256']==old_hash[(old_id[arm['id']],row['matrix'])]
  identity_checks+=1
  assert math.isclose(row['actual_r'],math.sqrt(row['delta_energy']/row['base_energy']),rel_tol=1e-13)
  for probe in row['probes']+[row['actual']]:
   assert 0<=probe['D']<=1+1e-10 and 0<=probe['max_angle_deg']<=90+1e-10 and probe['A']>=0
   assert len(probe['principal_angles_deg'])==64
   implied=math.sqrt(math.fsum(math.sin(math.radians(a))**2 for a in probe['principal_angles_deg'])/64)
   angle_errors.append(abs(implied-probe['D']))
   assert abs(implied-probe['D'])<1e-10
 for index,r in enumerate(m['lengths']):
  assert all(row['probes'][index]['r']==r for row in selected)
  summary=next(x for x in d['results'] if x['model']==arm['id'] and x['r']==r)
  for key in ['D','A','max_angle_deg']:
   mean=math.fsum(row['probes'][index][key] for row in selected)/252
   assert math.isclose(mean,summary[key+'_mean'],rel_tol=1e-12,abs_tol=1e-15)
  for row in sorted(selected,key=lambda x:x['probes'][index]['max_angle_deg'],reverse=True)[:5]:
   probe=row['probes'][index]
   share=math.sin(math.radians(probe['max_angle_deg']))**2/(64*probe['D']**2) if probe['D'] else None
   diagnostics.append(dict(model=arm['id'],r=r,matrix=row['matrix'],D=probe['D'],A=probe['A'],max_angle_deg=probe['max_angle_deg'],base_gap=row['base_gap'],probe_gap=probe['gap'],largest_angle_energy_share=share))
 actual=next(x for x in d['actual'] if x['model']==arm['id'])
 expected=math.sqrt(math.fsum(row['actual']['spectral_change_sq'] for row in selected)/math.fsum(row['base_energy'] for row in selected))
 assert math.isclose(expected,actual['pooled_nss'],rel_tol=1e-13)
with (p/'boundary_diagnostics.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(diagnostics[0]));writer.writeheader();writer.writerows(diagnostics)
validation=json.loads((p/'validation.json').read_text())
assert validation['models_verified']==10
reader=json.loads((p/'reader_validation.json').read_text())
assert len(reader)==23 and sum(row.get('torch_bitwise_equal',False) for row in reader)==20
files=['results.json','summary.csv','actual.csv','per_matrix.csv','by_layer.csv','by_projection.csv','boundary_diagnostics.csv','equal_step_curves.png','equal_step_curves.pdf','validation.json','reader_validation.json','manifest.json','measure_equal_step_geometry.py','plot_results.py','verify_results.py','validate.py','validate_reader.py','run.sbatch','validate.sbatch','validate_reader.sbatch']
verification=dict(models=10,science10_models=3,science50_models=7,matrix_records=2520,normalized_probe_records=12600,
 verified_math_content_hashes=identity_checks,max_D_angle_identity_error=max(angle_errors),
 real_probe_max_absolute_error=max(row['error'] for row in validation['real_probe_errors']),
 sha256={name:hashlib.sha256((p/name).read_bytes()).hexdigest() for name in files})
(p/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
with zipfile.ZipFile(p/'equal_step_results.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
 for name in files+['verification.json']:archive.write(p/name,arcname=name)
print(json.dumps(verification,indent=2))
