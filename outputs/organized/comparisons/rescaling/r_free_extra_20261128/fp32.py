import json,hashlib
from pathlib import Path
import numpy as np
import torch
from measure_equal_step_geometry import NumpySource
from measure_base_tail_energy import prepare
from free_metrics import measure
config=json.loads(Path('manifest.json').read_text());model=config['models'][1];root=Path(model['actor']);chunks={};shapes={};sources=[]
suffix=tuple(f'{p}_proj.weight' for p in ['q','k','v','o','gate','up','down'])
for rank in range(4):
 path=root/f'model_world_size_4_rank_{rank}.pt';state=torch.load(path,map_location='cpu',weights_only=False)
 sources.append(dict(path=str(path),size=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns))
 for name,t in state.items():
  if not name.endswith(suffix):continue
  if hasattr(t,'_local_tensor'):
   placements=[p for p in t.placements if not p.is_replicate()]
   assert len(placements)==1 and placements[0].is_shard() and placements[0].dim==0,t.placements
   shapes[name]=list(t.shape);local=t._local_tensor
  else:local=t
  assert local.dtype==torch.float32,(name,local.dtype)
  chunks.setdefault(name,[]).append(local.detach().clone().contiguous())
 del state
 print('LOADED RANK',rank,flush=True)
assert len(chunks)==252
base=NumpySource(config['base']);bf=NumpySource(model['bf16']);tensor_hashes={}
with Path('fp32.jsonl').open('w') as f:
 for name in sorted(chunks):
  tensor=torch.cat(chunks.pop(name),dim=0)
  if name in shapes:assert list(tensor.shape)==shapes[name]
  tensor_hashes[name]=hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
  a=tensor.numpy().astype(np.float64);w,_=base.get(name);b,dtype=bf.get(name)
  assert a.shape==w.shape==b.shape and dtype=='torch.bfloat16'
  bits=tensor.numpy().view(np.uint32)
  rounded=((bits+np.uint32(0x7fff)+((bits>>16)&1))&np.uint32(0xffff0000)).view(np.float32)
  assert np.array_equal(rounded,b),name
  result=measure(a-w,prepare(w,config['protection']))
  row=dict(checkpoint=model['checkpoint'],method=model['method'],step=model['step'],matrix=name,shape=list(w.shape),precision='FP32',precision_pair_exact=True,metrics=result)
  f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();print('DONE',name,flush=True)
  del tensor,a,w,b
Path('fp32_provenance.json').write_text(json.dumps(dict(source_shards=sources,storage_dtype='F32',projection_count=252,tensor_sha256=tensor_hashes,full_precision_roundtrip_to_matching_BF16=True,processing='merge FP32 projections in memory; project directly; no full-model export or BF16 roundtrip before measurement'),indent=2)+'\n')
