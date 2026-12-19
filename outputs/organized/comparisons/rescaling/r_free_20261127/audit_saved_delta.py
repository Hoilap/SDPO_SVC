import json,math
from pathlib import Path
import numpy as np
from scipy.linalg import svdvals
from measure_equal_step_geometry import NumpySource

def audit():
 base=NumpySource(Path('/share/home/dengkn/model/Qwen3-4B-Instruct-2507'));fp=NumpySource(Path('fp32_projections'))
 names=sorted(fp.keys);out=[]
 for name in ['model.layers.0.self_attn.q_proj.weight','model.layers.0.mlp.gate_proj.weight']:
  w,_=base.get(name);a,_=fp.get(name);s=svdvals(a-w,check_finite=False)
  p=Path('/share/home/dengkn/SDPO_SVC/outputs/math_674031_geometry/674031')/f'part_{names.index(name)%16}'/'matrices.jsonl'
  old=next(json.loads(line) for line in p.read_text().splitlines() if json.loads(line)['matrix']==name)['spectrum']
  b=np.array(old['singular_values']);threshold=s[0]*max(w.shape)*2**-23
  out.append(dict(matrix=name,shape=list(w.shape),FP32_saved_delta_rank=int(np.sum(s>threshold)),BF16_saved_delta_rank=int(np.sum(b>b[0]*max(w.shape)*2**-23)),FP32_rank130_residual_energy=float(np.sum(s[130:]**2)/np.sum(s*s)),BF16_rank130_residual_energy=float(np.sum(b[130:]**2)/np.sum(b*b)),working_precision='FP64 SVD for FP32 stored delta; FP32 relative numerical rank tolerance'))
 Path('saved_delta_rank_audit.json').write_text(json.dumps(out,indent=2)+'\n');return out
