import argparse,json,hashlib
from pathlib import Path
import numpy as np
from free_metrics import measure
from measure_base_tail_energy import prepare
from measure_equal_step_geometry import NumpySource
p=argparse.ArgumentParser();p.add_argument('part',type=int);part=p.parse_args().part
config=json.loads(Path('manifest.json').read_text());base=NumpySource(config['base'])
sources=[(m,NumpySource(m['fp32']),NumpySource(m['bf16'])) for m in config['models']]
names=sorted(sources[0][1].keys);assert len(names)==252
for m,fp,bf in sources:assert fp.keys==set(names) and set(names)<=base.keys and set(names)<=bf.keys
out=Path(f'part-{part}.jsonl');old=[json.loads(s) for s in out.read_text().splitlines()] if out.exists() else [];done={(x['checkpoint'],x['matrix']) for x in old}
with out.open('a') as f:
 for name in names[part::16]:
  w,_=base.get(name);basis=prepare(w,config['protection'])
  seed=int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],'little');rng=np.random.default_rng(seed);d=min(w.shape)-basis[5];z=rng.normal(size=(max(w.shape)-basis[5],d));sg=np.linalg.svd(z,compute_uv=False);pg=sg/sg.sum();gaussian=float(np.exp(-(pg*np.log(pg)).sum())/d)
  for m,fp,bf in sources:
   if (m['checkpoint'],name) in done:continue
   a,dtype=fp.get(name);b,bdtype=bf.get(name)
   assert dtype=='torch.float32' and bdtype=='torch.bfloat16',(m,name,dtype,bdtype)
   assert a.shape==b.shape==w.shape
   bits=a.astype(np.float32).view(np.uint32)
   rounded=((bits+np.uint32(0x7fff)+((bits>>16)&1))&np.uint32(0xffff0000)).view(np.float32)
   assert np.array_equal(rounded,b),(m['checkpoint'],name,'FP32/BF16 correspondence mismatch')
   row=dict(checkpoint=m['checkpoint'],method=m['method'],step=m['step'],matrix=name,shape=list(w.shape),gaussian_R_free=gaussian,precision_pair_exact=True,FP32=measure(a-w,basis),BF16=measure(b-w,basis),bf16_export_error_norm=float(np.linalg.norm(b-a)))
   f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();print('DONE',m['checkpoint'],name,flush=True)
