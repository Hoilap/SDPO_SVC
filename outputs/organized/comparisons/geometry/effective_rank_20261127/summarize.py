import csv,hashlib,json,math,tarfile
from pathlib import Path
from rank_metrics import rank_metrics
P=Path(__file__).resolve().parent;REPO=P.parents[1]
requested=list(csv.DictReader((REPO/'outputs/top1_matrix_mean_20261127/summary.csv').open()))
remote=json.loads((P/'remote_results.json').read_text());available={(r['job'],r['step']):r for r in remote['results']}
for job,path in [('668499',REPO/'outputs/job_668499_analysis/results.tar.gz'),('668025',REPO/'outputs/grpo668025_svd_step50_20261115/delta_spectrum.json')]:
 if path.suffix=='.gz':
  with tarfile.open(path) as t:data=json.load(t.extractfile('delta_spectrum.json'))
 else:data=json.loads(path.read_text())
 assert data['base']==remote['base']
 available[job,50]=dict(job=job,step=50,base=data['base'],trained=data['trained'],source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest()},matrices=[dict(matrix=name,**rank_metrics(r['singular_values'],r['shape'])) for name,r in data['matrices'].items()])
summary=[];matrices=[]
metrics=['numerical_rank','entropy_rank_sigma','entropy_rank_energy','effective_over_rank_sigma','effective_over_rank_energy','stable_rank','participation_rank','rank90','rank99','entropy_rank_sigma_full','entropy_rank_energy_full']
for req in requested:
 job=req['job'];step=int(req['step']);case=available[job,step];rows=case['matrices']
 assert len(rows)==len({r['matrix'] for r in rows})==252
 zero=sum(r['numerical_rank']==0 for r in rows)
 result=dict(experiment=req['experiment'],job=job,step=step,matrix_count=252,zero_update_matrices=zero)
 for key in metrics:
  vals=[r[key] for r in rows if r[key] is not None]
  result[key+'_mean']=math.fsum(vals)/len(vals) if vals else None
 result['ratio_of_mean_ranks_sigma']=result['entropy_rank_sigma_mean']/result['numerical_rank_mean'] if result['numerical_rank_mean'] else None
 for r in rows:
  assert r['rank_slots'] in [1024,2560]
  assert r['numerical_rank']<=r['rank_slots']
  if r['numerical_rank']:
   assert 0<r['effective_over_rank_sigma']<=1+1e-10 and 0<r['effective_over_rank_energy']<=1+1e-10
  matrices.append(dict(experiment=req['experiment'],job=job,step=step,**r))
 summary.append(result)
for name,rows in [('summary.csv',summary),('per_matrix.csv',matrices)]:
 with (P/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
metadata=dict(stage='Math',delta='W_math - W_base',base=remote['base'],matrix_scope='36 layers * q/k/v/o/gate/up/down',ordinary_rank='sigma > sigma_max * max(m,n) * eps_FP32',effective_rank='exp(-sum(p log p)) after same numerical-rank cutoff; p=sigma/sum(sigma)',energy_effective_rank='same entropy formula with p=sigma^2/sum(sigma^2), after cutoff',ratio_primary='mean_i(effective_rank_i/numerical_rank_i); not ratio of means',uncut_entropy_ranks_also_saved=True,source_sha256={f'{job}-{step}':case['source_sha256'] for (job,step),case in available.items()},results=summary)
(P/'results.json').write_text(json.dumps(metadata,indent=2)+'\n')
print('CHECKPOINTS',len(summary),'MATRICES',len(matrices))
for r in summary:print(r['job'],r['step'],round(r['numerical_rank_mean'],2),round(r['entropy_rank_sigma_mean'],2),round(r['entropy_rank_energy_mean'],2),round(r['effective_over_rank_sigma_mean'],4),round(r['stable_rank_mean'],2))
