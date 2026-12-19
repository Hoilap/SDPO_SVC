import json,tempfile
from pathlib import Path
import numpy as np
from measure_equal_step_geometry import NumpySource

checks=[]
for dtype,npdtype,values in [('BF16','<u2',[0,0x3f80,0xc000,0x3c00]),('F32','<f4',[0.,1.,-2.,.0078125]),('F64','<f8',[0.,1.,-2.,.0078125])]:
 with tempfile.TemporaryDirectory() as directory:
  a=np.array(values,dtype=npdtype)
  header=json.dumps({'x':dict(dtype=dtype,shape=[2,2],data_offsets=[0,a.nbytes])}).encode()
  file=Path(directory)/'model.safetensors';file.write_bytes(len(header).to_bytes(8,'little')+header+a.tobytes())
  got,_=NumpySource(Path(directory)).get('x')
  assert np.array_equal(got,np.array([0.,1.,-2.,.0078125]).reshape(2,2))
  checks.append(dict(dtype=dtype,synthetic_exact=True))
import torch
from verl.model_merger.svc import TensorSource
manifest=json.loads(Path('manifest.json').read_text())
name='model.layers.0.self_attn.k_proj.weight'
for arm in manifest['models']:
 for key in ['base','target']:
  got,dtype=NumpySource(Path(arm[key])).get(name)
  expected=TensorSource(Path(arm[key])).get_tensor(name).double().numpy()
  assert got.tobytes()==expected.tobytes(),(arm['id'],key,dtype)
  checks.append(dict(model=arm['id'],side=key,dtype=dtype,torch_bitwise_equal=True))
Path('reader_validation.json').write_text(json.dumps(checks,indent=2)+'\n')
print('PASS: BF16/FP32/FP64 synthetic tensors and 20 real checkpoint tensors bitwise equal to PyTorch',flush=True)
