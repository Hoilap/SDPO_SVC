import ast,json,os,pathlib,sys,tempfile,types
ROOT=pathlib.Path(__file__).resolve().parent
class Tokenizer:
    backend_tokenizer=types.SimpleNamespace(to_str=lambda:'fake')
    def apply_chat_template(self,*a,**kw):return 'prompt'
    def __call__(self,*a,**kw):return {'input_ids':[1]}

def check(path,cpus,wrapper=None):
    tree=ast.parse(path.read_text());tree.body=[n for n in tree.body if not(isinstance(n,ast.ImportFrom) and n.module=='transformers') and not(isinstance(n,ast.Import) and any(a.name=='pyarrow.parquet' for a in n.names))]
    g={'__name__':'inspection','__file__':str(path)};exec(compile(tree,str(path),'exec'),g)
    g['pq']=types.SimpleNamespace(read_table=lambda *a,**k:types.SimpleNamespace(to_pylist=lambda:[{'prompt':[], 'data_source':'code'}]*5),read_metadata=lambda *a:types.SimpleNamespace(num_rows=5))
    g['AutoTokenizer']=types.SimpleNamespace(from_pretrained=lambda *a,**k:Tokenizer())
    captured=[]
    def run(command,**kwargs):
        opts=dict(a.lstrip('+').split('=',1) for a in command if '=' in a)
        assert opts['trainer.validation_pipeline']=='True'
        assert opts['trainer.validation_reward_num_workers']=='2'
        assert opts['reward_model.enable']==opts['reward_model.use_reward_loop']=='False'
        assert opts['ray_kwargs.ray_init.num_cpus']==str(cpus)
        assert opts['data.val_max_samples']=='-1' and opts['data.training_val_fraction']=='1.0'
        assert opts['actor_rollout_ref.rollout.val_kwargs.n']=='8'
        assert kwargs['env']['CODE_REWARD_MAX_CONCURRENCY']=='2'
        (pathlib.Path(opts['trainer.validation_data_dir'])/'0.metrics.json').write_text(json.dumps({'num_samples':40}))
        captured.append(command)
    if wrapper:
        t=ast.parse(wrapper.read_text());t.body=[n for n in t.body if not(isinstance(n,ast.ImportFrom) and n.module=='experiments.continual')]
        w={'__name__':'inspection','warmup_ab_evaluate':g};exec(compile(t,str(wrapper),'exec'),w)
        w['subprocess']=types.SimpleNamespace(run=run)
        g['subprocess']=types.SimpleNamespace(run=w['evaluator_run'])
    else:g['subprocess']=types.SimpleNamespace(run=run)
    with tempfile.TemporaryDirectory() as directory:
        p=pathlib.Path(directory);(p/'config.json').touch();(p/'model.safetensors').touch()
        sys.argv=['eval','--model',str(p),'--name','code','--val-files','fake.parquet','--output-root',str(p/'out')]
        os.environ['SLURM_CPUS_PER_TASK']=str(cpus)
        g['main']()
        invocation=json.loads((p/'out/code/invocation.json').read_text());assert invocation==captured[0]
    return {'path':str(path),'cpus':cpus,'pipeline':True,'n':8,'responses':40}
results=[]
for root in (ROOT/'bundle/outputs/sdpo_full').iterdir():results.append(check(root/'source/experiments/continual/warmup_ab_evaluate.py',16,root/'evaluate.py'))
root=ROOT/'bundle/outputs/lora_group_weights/tail-668542-tool50-code20-20261116'
results.append(check(root/'evaluation_source/experiments/continual/warmup_ab_evaluate.py',24))
(ROOT/'invocation_checks.json').write_text(json.dumps(results,indent=2)+'\n')
print('ALL_THREE_ACTUAL_EVALUATOR_COMMANDS_VERIFIED')
