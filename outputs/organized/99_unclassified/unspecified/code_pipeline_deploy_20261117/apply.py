import hashlib,json,os,pathlib,shutil,subprocess
base=pathlib.Path('/share/home/dengkn/SDPO_SVC');stage=base/'.runtime/code-pipeline-20261117';m=json.loads((stage/'manifest.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for job in m['jobs']:
 state=subprocess.check_output(['squeue','-h','-j',str(job),'-o','%T %r'],text=True).strip()
 assert state=='PENDING JobHeldUser',(job,state)
for name, info in m['files'].items():
 p=base/name
 assert sha(stage/'bundle'/name)==info['sha256']
 if info['previous_sha256'] is not None:assert sha(p)==info['previous_sha256'],('Changed since backup',name)
for overlay in m['overlays']:
 src=pathlib.Path(overlay['source']);dst=pathlib.Path(overlay['destination'])
 assert not dst.exists(),dst
 for name,value in overlay['source_sha256'].items():assert sha(src/name)==value,('Historical source changed',name)
for name,info in m['files'].items():
 p=base/name
 if p.exists():
  backup=stage/'backup'/name;backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,backup)
for overlay in m['overlays']:
 dst=pathlib.Path(overlay['destination']);dst.mkdir()
 subprocess.run(['cp','-as',overlay['source']+'/.',str(dst)],check=True)
for name,info in m['files'].items():
 p=base/name;p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.pipeline-new');shutil.copyfile(stage/'bundle'/name,tmp);os.replace(tmp,p)
 assert sha(p)==info['sha256']
for root in [base/'outputs/sdpo_full/study-20261116-m50-s50-t50-c20',base/'outputs/sdpo_full/study-20261117-lr1e6-m50-s50-t50-c20']:
 snap=json.loads((root/'source_snapshot.json').read_text())
 for name,value in snap['source_sha256'].items():assert sha(root/'source'/name)==value,(root,name)
 marker=json.loads((root/'preflight_passed.json').read_text())
 assert marker['snapshot_sha256']==sha(root/'source_snapshot.json')
 assert marker['driver_sha256']==sha(root/'launch.py')
 assert marker['evaluator_sha256']==sha(root/'evaluate.py')
 print('SNAPSHOT_VERIFIED',root, len(snap['source_sha256']),flush=True)
root=base/'outputs/lora_group_weights/tail-668542-tool50-code20-20261116';marker=json.loads((root/'preflight.json').read_text())
assert marker['driver_sha256']==sha(root/'lora_tail_668542.py')
for key,src in [('source_sha256',marker['source']),('evaluation_sha256',marker['evaluation_source'])]:
 for name,value in marker[key].items():assert sha(pathlib.Path(src)/name)==value,(key,name)
print('LORA_TRAIN_AND_EVAL_HASHES_VERIFIED',flush=True)
for overlay in m['overlays']:
 for name,value in overlay['source_sha256'].items():assert sha(pathlib.Path(overlay['source'])/name)==value
print('HISTORICAL_SOURCE_UNCHANGED',flush=True)
(stage/'applied.json').write_text(json.dumps(m,indent=2)+'\n')
