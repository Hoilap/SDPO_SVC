import json,math
from pathlib import Path
import numpy as np
from scipy.linalg import qr
from measure_equal_step_full_left import prepare,value
from measure_equal_step_geometry import NumpySource
rng=np.random.default_rng(42);lengths=[1e-4,3e-4,1e-3,3e-3,1e-2];errors=[]
def direct(w,probe):
 if w.shape[0]<=w.shape[1]:return 0.
 q0=qr(w,mode='economic',check_finite=False)[0]
 q1=qr(probe,mode='economic',check_finite=False)[0]
 return float(np.linalg.norm(q1-q0@(q0.T@q1))/math.sqrt(w.shape[1]))
for shape in [(16,10),(10,16),(10,10)]:
 w=rng.normal(size=shape);d=rng.normal(size=shape)*.01
 a=prepare(w,w+d);b=prepare(w,w+d/10);h=d*np.linalg.norm(w)/np.linalg.norm(d)
 for r in lengths:
  got=value(a,r);expected=direct(w,w+r*h);errors.append(abs(got-expected))
  assert np.isclose(got,expected,rtol=1e-7,atol=1e-11),(shape,r,got,expected)
  assert np.isclose(got,value(b,r),rtol=1e-7,atol=1e-11)
m=json.loads(Path('manifest.json').read_text());arm=m['models'][0];name='model.layers.0.self_attn.q_proj.weight'
w,_=NumpySource(Path(arm['base'])).get(name);t,_=NumpySource(Path(arm['target'])).get(name)
a=prepare(w,t);h=(t-w)*np.linalg.norm(w)/np.linalg.norm(t-w)
real=[]
for r in [1e-4,1e-3]:
 got=value(a,r);expected=direct(w,w+r*h);error=abs(got-expected);errors.append(error)
 assert np.isclose(got,expected,rtol=1e-6,atol=1e-10),(r,got,expected)
 fallback=value(a,r,force_qr=True)
 assert np.isclose(fallback,expected,rtol=1e-7,atol=1e-10)
 real.append(dict(r=r,computed=got,direct_QR=expected,QR_fallback=fallback,error=error))
validation=dict(synthetic_shapes=3,wide_and_square_structural_zero_verified=True,scale_invariance=True,real_matrix=name,real_checks=real,max_absolute_error=max(errors))
Path('validation.json').write_text(json.dumps(validation,indent=2)+'\n');print(json.dumps(validation,indent=2),flush=True)
