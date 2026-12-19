import json,math,time
from pathlib import Path
import numpy as np
from scipy.linalg import svd
from measure_equal_step_geometry import analyze,compare

rng=np.random.default_rng(42)
lengths=[1e-4,3e-4,1e-3,3e-3,1e-2]
checks=[]
for shape in [(16,10),(10,16),(10,10)]:
 w=rng.normal(size=shape);delta=rng.normal(size=shape)*.01;k=3
 a=analyze(w,w+delta,k,lengths)
 scaled=analyze(w,w+delta/10,k,lengths)
 u,s,vh=svd(w,full_matrices=False)
 h=delta*np.linalg.norm(w)/np.linalg.norm(delta)
 for index,r in enumerate(lengths):
  u1,s1,_=svd(w+r*h,full_matrices=False)
  direct=compare(s,u[:,:k],s1,u1[:,:k],k)
  for key in ['D','A','max_angle_deg']:
   assert np.isclose(a['probes'][index][key],direct[key],rtol=1e-7,atol=1e-11),(shape,key,a['probes'][index][key],direct[key])
   assert np.isclose(a['probes'][index][key],scaled['probes'][index][key],rtol=1e-7,atol=1e-11),(shape,key)
 checks.append(dict(shape=shape,direct_svd=True,scale_invariance=True))
w=np.diag(np.arange(10.,0.,-1.));d=np.zeros_like(w);d[0,0]=1
x=analyze(w,w+d,3,lengths)
assert max(p['D'] for p in x['probes'])<1e-12
for p in x['probes']:
 expected=p['r']*np.linalg.norm(w)/np.linalg.norm(np.diag(w)[:3])
 assert np.isclose(p['A'],expected,rtol=1e-10,atol=1e-12)
checks.append(dict(amplitude_without_rotation=True))
from verl.model_merger.svc import TensorSource,DEFAULT_WEIGHT_SUFFIXES
manifest=json.loads(Path('manifest.json').read_text())
for arm in manifest['models']:
 sources=[TensorSource(Path(arm[key])) for key in ['base','target']]
 names=[{n for n in source.keys if n.endswith(DEFAULT_WEIGHT_SUFFIXES)} for source in sources]
 assert len(names[0])==252 and names[0]==names[1],arm
arm=manifest['models'][0];name='model.layers.0.self_attn.k_proj.weight'
w,t=[TensorSource(Path(arm[key])).get_tensor(name).double().numpy() for key in ['base','target']]
start=time.monotonic();result=analyze(w,t,64,lengths)
u,s,_=svd(w,full_matrices=False)
h=(t-w)*np.linalg.norm(w)/np.linalg.norm(t-w)
errors=[]
for index in [0,2,4]:
 r=lengths[index];u1,s1,_=svd(w+r*h,full_matrices=False)
 direct=compare(s,u[:,:64],s1,u1[:,:64],64)
 for key in ['D','A','max_angle_deg']:
  errors.append(dict(r=r,key=key,error=abs(direct[key]-result['probes'][index][key])))
  assert np.isclose(direct[key],result['probes'][index][key],rtol=1e-5,atol=1e-9),errors[-1]
actual=svd(t,compute_uv=False)
direct_nss=float(np.linalg.norm(actual-s)/np.linalg.norm(s))
assert np.isclose(direct_nss,result['actual']['nss'],rtol=1e-5,atol=1e-10)
validation=dict(synthetic=checks,models_verified=len(manifest['models']),matrix_count=252,
 real_matrix=name,real_shape=list(w.shape),real_probe_errors=errors,direct_nss=direct_nss,
 computed_nss=result['actual']['nss'],seconds=time.monotonic()-start)
Path('validation.json').write_text(json.dumps(validation,indent=2)+'\n')
print(json.dumps(validation,indent=2),flush=True)
