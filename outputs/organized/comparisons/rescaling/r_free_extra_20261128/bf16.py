import json,sys
from pathlib import Path
from measure_base_tail_energy import prepare
from measure_equal_step_geometry import NumpySource
from free_metrics import measure
m=json.loads(Path('manifest.json').read_text());base=NumpySource(m['base']);sources=[(x,NumpySource(x['bf16'])) for x in m['models']]
suffix=tuple(f'{p}_proj.weight' for p in ['q','k','v','o','gate','up','down'])
names=sorted(n for n in base.keys if n.endswith(suffix));assert len(names)==252
out=Path(f'bf16-part-{int(sys.argv[1])}.jsonl');done={(r['checkpoint'],r['matrix']) for r in map(json.loads,out.read_text().splitlines())} if out.exists() else set()
with out.open('a') as f:
 for name in names[int(sys.argv[1])::16]:
  w,_=base.get(name);basis=prepare(w,m['protection'])
  for model,source in sources:
   if (model['checkpoint'],name) in done:continue
   b,dtype=source.get(name);assert dtype=='torch.bfloat16' and b.shape==w.shape
   row=dict(checkpoint=model['checkpoint'],method=model['method'],step=model['step'],matrix=name,shape=list(w.shape),precision='BF16',metrics=measure(b-w,basis))
   f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();print('DONE',model['checkpoint'],name,flush=True)
