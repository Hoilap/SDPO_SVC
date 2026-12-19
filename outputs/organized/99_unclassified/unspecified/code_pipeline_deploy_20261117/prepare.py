import ast, hashlib, importlib.util, json, pathlib, shutil, subprocess
R=pathlib.Path('outputs/code_pipeline_deploy_20261117')
O=R/'original'; B=R/'bundle'; C=R/'canonical'; remote='/share/home/dengkn/SDPO_SVC'
for name in ['verl/trainer/ppo/ray_trainer.py','verl/trainer/ppo/reward.py','verl/trainer/ppo/validation_pipeline.py']:
 p=C/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(subprocess.check_output(['git','show','1824ec7:'+name]))
spec=importlib.util.spec_from_file_location('upgrade', 'experiments/continual/validation_pipeline_snapshot.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
if B.exists():shutil.rmtree(B)
shutil.copytree(O,B)
lora='outputs/lora_group_weights/tail-668542-tool50-code20-20261116'
parent='outputs/lora_group_weights/study-20261115/source'
shutil.copytree(B/parent,B/lora/'evaluation_source')
shutil.rmtree(B/parent)
manifest={'files':{},'overlays':[{ 'source':remote+'/'+parent, 'destination':remote+'/'+lora+'/evaluation_source'}],'jobs':[668930,668901,669355]}
sources=[B/lora/'evaluation_source']+[p/'source' for p in (B/'outputs/sdpo_full').iterdir()]
for s in sources:
 changed=m.upgrade(s,C)
 for name in changed:
  compile((s/name).read_text(),str(s/name),'exec')
for root in (B/'outputs/sdpo_full').iterdir():
 snap=read(root/'source_snapshot.json')
 for name in [m.TRAINER,m.REWARD,m.PIPELINE,m.EVALUATOR]:snap['source_sha256'][name]=sha(root/'source'/name)
 write(root/'source_snapshot.json',snap)
 # Wrapper must save the actual CPU/GPU-adjusted command.
 p=root/'evaluate.py';t=p.read_text().replace('import subprocess\n','import subprocess\nimport json\nfrom pathlib import Path\n')
 t=t.replace('    return subprocess.run(command, **kwargs)', '''    output = next(arg.split("=", 1)[1] for arg in command if arg.startswith("trainer.validation_data_dir="))
    (Path(output) / "invocation.json").write_text(json.dumps(command, indent=2) + "\\n")
    return subprocess.run(command, **kwargs)''');p.write_text(t)
 marker=read(root/'preflight_passed.json');marker['snapshot_sha256']=sha(root/'source_snapshot.json');marker['evaluator_sha256']=sha(p);write(root/'preflight_passed.json',marker)
root=B/lora;p=root/'lora_tail_668542.py';t=p.read_text()
t=t.replace('    evidence = dict(parent_job=', '''    evaluation_source = root / "evaluation_source"
    evaluation_hashes = {name: digest(evaluation_source / name) for name in '''+repr([m.TRAINER,m.REWARD,m.PIPELINE,m.EVALUATOR])+'''}
    evidence = dict(evaluation_source=str(evaluation_source), evaluation_sha256=evaluation_hashes,
                    parent_job=''')
t=t.replace('        subprocess.run([sys.executable, str(source / "experiments/continual/warmup_ab_evaluate.py"),', '''        evaluation_source = Path(evidence["evaluation_source"])
        for filename, checksum in evidence["evaluation_sha256"].items():
            assert digest(evaluation_source / filename) == checksum, "Evaluation runtime changed: " + filename
        evaluation_env = dict(os.environ, PYTHONPATH=str(evaluation_source), CODE_REWARD_MAX_CONCURRENCY="2")
        subprocess.run([sys.executable, str(evaluation_source / "experiments/continual/warmup_ab_evaluate.py"),''')
t=t.replace('"--val-files", *plan["validation"]], cwd=source, check=True)', '"--val-files", *plan["validation"]], cwd=evaluation_source, env=evaluation_env, check=True)')
p.write_text(t)
marker=read(root/'preflight.json');marker.update(driver_sha256=sha(p),evaluation_source=remote+'/'+lora+'/evaluation_source',evaluation_sha256={name:sha(root/'evaluation_source'/name) for name in [m.TRAINER,m.REWARD,m.PIPELINE,m.EVALUATOR]});write(root/'preflight.json',marker)
for p in B.rglob('*'):
 if not p.is_file():continue
 name=str(p.relative_to(B));old=O/name
 if old.exists() and p.read_bytes()==old.read_bytes():continue
 if p.suffix=='.py':compile(p.read_text(),name,'exec')
 manifest['files'][name]={'sha256':sha(p),'previous_sha256':sha(old) if old.exists() else None}
write(R/'manifest.json',manifest)
print(json.dumps(manifest,indent=2))
