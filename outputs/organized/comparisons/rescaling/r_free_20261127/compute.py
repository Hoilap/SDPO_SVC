import argparse,json,hashlib,math
from pathlib import Path
import numpy as np
from measure_base_tail_energy import prepare
from measure_equal_step_geometry import NumpySource
from free_metrics import measure
p=argparse.ArgumentParser();p.add_argument('part',type=int);args=p.parse_args()
base=NumpySource(Path('/share/home/dengkn/model/Qwen3-4B-Instruct-2507'))
fp=NumpySource(Path('fp32_projections'))
bf=NumpySource(Path('/share/home/dengkn/SDPO_SVC/outputs/sdpo_sst_refresh10/study-20261119-m50-s50/sdpo/hf_models/01-math-raw'))
names=sorted(fp.keys);assert len(names)==252
out=Path(f'part-{args.part}.jsonl');old=[json.loads(t) for t in out.read_text().splitlines()] if out.exists() else [];done={t['matrix'] for t in old}
with out.open('a') as f:
 for name in names[args.part::16]:
  if name in done:continue
  w,_=base.get(name);a,_=fp.get(name);b,_=bf.get(name)
  basis=prepare(w,.99)
  seed=int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],'little')
  rng=np.random.default_rng(seed);d=min(w.shape)-basis[5];z=rng.normal(size=(max(w.shape)-basis[5],d));sg=np.linalg.svd(z,compute_uv=False);pg=sg/sg.sum();gaussian=float(np.exp(-(pg*np.log(pg)).sum())/d)
  row=dict(gaussian_R_free=gaussian,matrix=name,shape=list(w.shape),reference='initial base; fixed basis; cumulative Math50 delta',FP32=measure(a-w,basis),BF16=measure(b-w,basis),bf16_export_error_norm=float(np.linalg.norm(b-a)))
  f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();print('DONE',name,flush=True)
