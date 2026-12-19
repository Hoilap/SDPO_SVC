import csv,json,zipfile,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
with zipfile.ZipFile(p/'r_free_extra.zip') as z:
 assert z.testzip() is None
 assert all('/' not in name and '\\' not in name for name in z.namelist())
 z.extractall(p)
v=json.loads((p/'verification.json').read_text())
for name,digest in v['sha256'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest,name
r=json.loads((p/'results.json').read_text());old=json.loads((p.parent.parent/'geometry/base_tail_energy_20261126/results.json').read_text())
old={(x['checkpoint'],x['matrix']):x for x in old['matrices']}
errors=[];energy_errors=[]
for row in r['matrices']:
 q=row['metrics'];assert 0<q['R_free']<=1+1e-10
 assert q['free_rank_slots']==min(row['shape'])-q['k']
 assert q['k']==int(.99*min(row['shape']))
 if row['checkpoint']=='668980-50' or row['precision']=='BF16':
  prior=old[(row['checkpoint'],row['matrix'])]
  assert prior['storage_dtype']=={'FP32':'torch.float32','BF16':'torch.bfloat16'}[row['precision']]
  errors.append(abs(q['tail_energy_fraction']-prior['tail_energy_fraction']))
  energy_errors.append(abs(q['delta_energy']-prior['delta_energy'])/max(prior['delta_energy'],1e-30))
assert len(errors)==504 and max(errors)<1e-11 and max(energy_errors)<1e-11
assert len(r['matrices'])==756
assert sum(x.get('precision_pair_exact',False) for x in r['matrices'])==252
checks=dict(archive_CRC_pass=True,recorded_sha256_pass=True,independent_prior_energy_records=504,max_independent_tail_fraction_error=max(errors),max_independent_delta_energy_relative_error=max(energy_errors),FP32_to_BF16_exact_pairs=252)
(p/'local_verification.json').write_text(json.dumps(checks,indent=2)+'\n')
priorp=p.parent/'r_free_compare_20261128'
prior=json.loads((priorp/'results.json').read_text())
assert prior['manifest']['base']==r['manifest']['base'] and prior['manifest']['protection']==r['manifest']['protection']
columns=['checkpoint','method','step','precision','matrix_count','R_free_mean','R_free_energy_mean','tail_energy_fraction_pooled','source']
records=[dict(**{k:row[k] for k in columns if k!='source'},source=str(priorp/'summary.csv')) for row in prior['summary']]
records += [dict(**{k:row[k] for k in columns if k!='source'},source=str(p/'summary.csv')) for row in r['summary']]
with (p/'combined_summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(records)
s=json.loads((p/'submission.json').read_text());s['status']='completed and verified';(p/'submission.json').write_text(json.dumps(s,indent=2)+'\n')
print(json.dumps(dict(summary=r['summary'],verification=checks),indent=2))
