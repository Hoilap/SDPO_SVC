import csv,json,hashlib,math,zipfile
from pathlib import Path
p=Path(__file__).resolve().parent
with zipfile.ZipFile(p/'r_free_compare.zip') as z:
 assert z.testzip() is None
 assert all('/' not in name and '\\' not in name for name in z.namelist())
 z.extractall(p)
v=json.loads((p/'verification.json').read_text())
for name,digest in v['sha256'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest,name
r=json.loads((p/'results.json').read_text());rows=r['matrices']
assert len(rows)==756 and all(row['precision_pair_exact'] for row in rows)
prior=json.loads((p.parent/'r_free_20261127/results.json').read_text())
prior_sst={row['matrix']:row for row in prior['matrices']}
old_tail=json.loads((p.parent.parent/'geometry/base_tail_energy_20261126/results.json').read_text())
old_tail={(row['checkpoint'],row['matrix']):row for row in old_tail['matrices']}
errors=[];sst_errors=[]
for row in rows:
 for dtype in ['FP32','BF16']:
  q=row[dtype];assert 0<q['R_free']<=1+1e-10 and q['free_rank_slots']==min(row['shape'])-q['k']
  assert 0<=q['tail_energy_fraction']<=1+1e-10
  if row['checkpoint']=='674031':sst_errors.append(abs(q['R_free']-prior_sst[row['matrix']][dtype]['R_free']))
 errors.append(abs(row['BF16']['tail_energy_fraction']-old_tail[(row['checkpoint'],row['matrix'])]['tail_energy_fraction']))
assert max(errors)<1e-11 and max(sst_errors)<1e-11
index={(x['checkpoint'],x['matrix']):x for x in rows};baseline=[x for x in rows if x['checkpoint']=='669355-50']
paired=[]
for job in ['668499','674031']:
 gains=[index[(job,b['matrix'])]['FP32']['R_free']-b['FP32']['R_free'] for b in baseline]
 paired.append(dict(checkpoint=job,reference='669355-50',matrix_count=252,R_free_greater_than_baseline=sum(g>0 for g in gains),R_free_mean_difference=math.fsum(gains)/252))
local=dict(archive_CRC_pass=True,recorded_sha256_pass=True,matrix_checkpoint_pairs=756,exact_precision_pairs=756,max_independent_BF16_energy_fraction_error=max(errors),max_recomputed_SST_R_free_error=max(sst_errors),FP32_paired_comparisons=paired)
(p/'local_verification.json').write_text(json.dumps(local,indent=2)+'\n')
s=json.loads((p/'submission.json').read_text());s['status']='completed and verified';(p/'submission.json').write_text(json.dumps(s,indent=2)+'\n')
print(json.dumps(dict(summary=r['summary'],verification=local),indent=2))
