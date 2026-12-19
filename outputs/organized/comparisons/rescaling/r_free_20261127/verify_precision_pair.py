import json
from pathlib import Path
import numpy as np
from measure_equal_step_geometry import NumpySource
fp=NumpySource(Path('fp32_projections'))
bf=NumpySource(Path('/share/home/dengkn/SDPO_SVC/outputs/sdpo_sst_refresh10/study-20261119-m50-s50/sdpo/hf_models/01-math-raw'))
rows=[]
for name in sorted(fp.keys):
 a,_=fp.get(name);b,_=bf.get(name)
 bits=a.astype(np.float32).view(np.uint32)
 rounded=((bits+np.uint32(0x7fff)+((bits>>16)&1))&np.uint32(0xffff0000)).view(np.float32)
 assert np.isfinite(a).all() and np.isfinite(b).all()
 count=int(np.count_nonzero(rounded!=b));assert count==0,(name,count)
 rows.append(dict(matrix=name,nonmatching_elements=count))
Path('precision_pair_verification.json').write_text(json.dumps(dict(matrix_count=len(rows),assertion='round_to_nearest_even_bfloat16(FP32_actor) exactly equals HF BF16 for all projection elements',matrices=rows),indent=2)+'\n')
print('PASS: all 252 FP32 tensors round exactly to the analyzed BF16 export',flush=True)
