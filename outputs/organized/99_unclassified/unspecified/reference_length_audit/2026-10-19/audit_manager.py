import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

root = Path('/share/home/dengkn/SDPO_SVC')
tokenizer_path = root.parent / 'model/Qwen3-4B-Instruct-2507'
tok = Tokenizer.from_file(str(tokenizer_path / 'tokenizer.json'))
print('TOKENIZER_READY', flush=True)
results = []

def summarize(name, field, texts, files, note=''):
    texts = [str(x) for x in texts if x is not None]
    lens = []
    for start in range(0, len(texts), 128):
        lens.extend(len(x.ids) for x in tok.encode_batch(texts[start:start+128], add_special_tokens=False))
    a = np.array(lens)
    result = dict(dataset=name, field=field, n=len(texts), files=[str(p) for p in files], note=note)
    if len(a):
        result.update(mean=round(float(a.mean()),2), min=int(a.min()), max=int(a.max()),
                      **{'p'+str(p):round(float(np.percentile(a,p)),2) for p in [50,90,95,99]},
                      empty=int((a==0).sum()), **{'gt_'+str(n):int((a>n).sum()) for n in [2048,4096,8192]})
    results.append(result)
    print(json.dumps(result, ensure_ascii=False), flush=True)

def ground_truth(name, files, limit=None, note=''):
    texts=[]
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=['reward_model']):
            texts.extend(r['reward_model']['ground_truth'] for r in batch.to_pylist())
            if limit is not None and len(texts)>=limit:
                texts=texts[:limit]
                break
    summarize(name,'reward_model.ground_truth',texts,files,note)

ground_truth('DAPO-Math-17k/train',[root/'datasets/cl/math/DAPO-Math-17k/data/dapo-math-17k.parquet'],17917,'First source block only; final answers, no derivations')
for split in ['train','test']:
    for subject in ['biology','chemistry','material','physics']:
        ground_truth('Science/'+subject+'/'+split,[root/f'datasets/sciknoweval/{subject}/{split}.parquet'],note='Choice labels, no derivations')
    ground_truth('Tool/'+split,[root/f'datasets/tooluse/{split}.parquet'],note='Serialized tool-call JSON')
ground_truth('GPQA-Diamond/test',[root/'datasets/cl/science/gpqa/gpqa_diamond.parquet'],note='Choice labels, no derivations')
p=root/'datasets/cl/math/aime24/test-00000-of-00001.parquet'
summarize('AIME24/test','solution',[r['solution'] for r in pq.read_table(p,columns=['solution']).to_pylist()],[p],'Boxed final answers')
for name in ['aime25','math500']:
    p=root/f'datasets/cl/math/{name}/test.jsonl'
    rows=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    for field in ['answer','solution']:
        if any(field in r for r in rows):
            summarize(name+'/test',field,[r.get(field) for r in rows],[p])
p=root/'outputs/sdpo_svc_cl_try/114597/train_data/dolci-code.parquet'
print('CODE_REFERENCE_UNAVAILABLE '+json.dumps({'n':pq.ParquetFile(p).metadata.num_rows,'reason':'ground_truth contains test suites, not reference solution code'}),flush=True)
p=root/'outputs/sdpo_cl_try/124450/eval_data/aime24.parquet'
ground_truth('AIME24/test-normalized',[p],note='Boxed wrapper removed by experiment preprocessing')
p=root/'datasets/cl/code/LiveCodeBench-v6/test6.jsonl'
rows=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
print('LCB_FIELDS '+json.dumps({'n':len(rows),'keys':list(rows[0]),'nonempty_counts':{k:sum(bool(r.get(k)) for r in rows) for k in rows[0]}}),flush=True)
for field in ['solution','canonical_solution','reference_solution']:
    if any(r.get(field) for r in rows):
        summarize('LiveCodeBench-v6/test',field,[r.get(field) for r in rows],[p])
print('RESULT_JSON '+json.dumps({'tokenizer':str(tokenizer_path),'add_special_tokens':False,'truncation':False,'results':results},ensure_ascii=False),flush=True)
