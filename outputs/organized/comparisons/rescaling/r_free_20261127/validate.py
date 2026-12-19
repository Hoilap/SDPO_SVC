import json,math
from pathlib import Path
import numpy as np
from measure_base_tail_energy import prepare
from free_metrics import measure
rng=np.random.default_rng(42);err=[]
for shape in [(12,8),(8,12),(8,8)]:
 w=rng.normal(size=shape);d=rng.normal(size=shape);k=6
 u,s,vh=np.linalg.svd(w,full_matrices=True)
 c=u[:,k:].T@d@vh[k:].T
 expected=np.linalg.svd(c,compute_uv=False);p=expected/expected.sum();ratio=float(np.exp(-(p*np.log(p)).sum())/min(c.shape))
 got=measure(d,prepare(w,k/min(shape)))
 assert math.isclose(got['R_free'],ratio,rel_tol=1e-9,abs_tol=1e-12)
 assert math.isclose(got['R_free'],measure(d/10,prepare(w,k/min(shape)))['R_free'],rel_tol=1e-10)
 err.append(abs(got['R_free']-ratio))
Path('validation.json').write_text(json.dumps(dict(shapes=3,scale_invariance=True,max_ratio_error=max(err)),indent=2)+'\n');print('PASS',max(err),flush=True)
