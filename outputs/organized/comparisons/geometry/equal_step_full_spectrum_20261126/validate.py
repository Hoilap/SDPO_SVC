import json
from pathlib import Path
import numpy as np
from scipy.linalg import svdvals
from measure_equal_step_full_spectrum import analyze
from measure_equal_step_geometry import NumpySource
rng=np.random.default_rng(42);lengths=[1e-4,3e-4,1e-3,3e-3,1e-2];errors=[]
for shape in [(16,10),(10,16),(10,10)]:
 w=rng.normal(size=shape);delta=rng.normal(size=shape)*.01
 result,_=analyze(w,w+delta,lengths);scaled,_=analyze(w,w+delta/10,lengths)
 s=svdvals(w);h=delta*np.linalg.norm(w)/np.linalg.norm(delta)
 for i,r in enumerate(lengths):
  exact=float(np.linalg.norm(svdvals(w+r*h)-s)/np.linalg.norm(s))
  got=result['probes'][i]['full_nss'];errors.append(abs(exact-got))
  assert np.isclose(exact,got,rtol=1e-7,atol=1e-12)
  assert np.isclose(got,scaled['probes'][i]['full_nss'],rtol=1e-7,atol=1e-12)
m=json.loads(Path('manifest.json').read_text());arm=m['models'][0];name='model.layers.0.self_attn.k_proj.weight'
w,_=NumpySource(Path(arm['base'])).get(name);t,_=NumpySource(Path(arm['target'])).get(name)
result,_=analyze(w,t,lengths);s=svdvals(w);h=(t-w)*np.linalg.norm(w)/np.linalg.norm(t-w)
for i in [0,2,4]:
 r=lengths[i];exact=float(np.linalg.norm(svdvals(w+r*h)-s)/np.linalg.norm(s));got=result['probes'][i]['full_nss']
 errors.append(abs(exact-got));assert np.isclose(exact,got,rtol=1e-5,atol=1e-11),(r,exact,got)
validation=dict(synthetic_shapes=3,scaling_invariance=True,real_matrix=name,max_direct_svd_absolute_error=max(errors))
Path('validation.json').write_text(json.dumps(validation,indent=2)+'\n');print(json.dumps(validation),flush=True)
