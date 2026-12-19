import json, torch
from pathlib import Path
from safetensors import safe_open
root=Path(__file__).parent
p=json.loads((root/'provenance.json').read_text())
raw=Path(p['raw']); out=Path(p['output'])
def index(path):
 f=path/'model.safetensors.index.json'
 if f.exists(): return json.loads(f.read_text())['weight_map']
 with safe_open(str(path/'model.safetensors'),framework='pt',device='cpu') as s: return {k:'model.safetensors' for k in s.keys()}
a,b=index(raw),index(out)
assert a.keys()==b.keys()
changed=[]; total=0; maxdiff=0.
for shard in sorted(set(a.values())):
 with safe_open(str(raw/shard),framework='pt',device='cpu') as src:
  for key in sorted(k for k in a if a[k]==shard):
   with safe_open(str(out/b[key]),framework='pt',device='cpu') as dst:
    x,y=src.get_tensor(key),dst.get_tensor(key)
    assert x.shape==y.shape and x.dtype==y.dtype
    if not torch.equal(x,y):
     changed.append(key); maxdiff=max(maxdiff,(x.float()-y.float()).abs().max().item())
    total+=1
r=json.loads((out/'svc_report.json').read_text())
assert r['num_calibrated_layers']==252
result=dict(tensor_count=total,changed_tensors=changed,changed_count=len(changed),max_abs_difference=maxdiff,calibrated_matrix_count=252,gamma_min=min(x['gamma_min'] for x in r['layers']),gamma_max=max(x['gamma_max'] for x in r['layers']))
(root/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
