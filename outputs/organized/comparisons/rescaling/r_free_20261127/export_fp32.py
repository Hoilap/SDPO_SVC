import json,hashlib
from pathlib import Path
import torch
from safetensors.torch import save_file
root=Path('/share/home/dengkn/SDPO_SVC/outputs/sdpo_sst_refresh10/study-20261119-m50-s50/sdpo/checkpoints/math/global_step_50/actor')
out=Path('fp32_projections');out.mkdir(exist_ok=True)
suffix=tuple(f'{p}_proj.weight' for p in ['q','k','v','o','gate','up','down'])
chunks={};shapes={};sources=[]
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
weight_map={};hashes={}
for index,name in enumerate(sorted(chunks)):
 tensor=torch.cat(chunks.pop(name),dim=0)
 if name in shapes:assert list(tensor.shape)==shapes[name]
 filename=f'projection-{index:03}.safetensors';save_file({name:tensor},str(out/filename));weight_map[name]=filename
 hashes[name]=hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
 del tensor
(out/'model.safetensors.index.json').write_text(json.dumps(dict(weight_map=weight_map),indent=2)+'\n')
(out/'provenance.json').write_text(json.dumps(dict(source_shards=sources,storage_dtype='F32',projection_count=252,analysis_only=True,tensor_sha256=hashes),indent=2)+'\n')
print('EXPORTED 252 FP32 projection tensors without BF16 conversion',flush=True)
