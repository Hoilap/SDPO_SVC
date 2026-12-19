import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import subprocess
import sys

ROOT = Path('/share/home/dengkn/SDPO_SVC/outputs/seq_js_sdpo_m50_s50_20261122')

def repetition(ids):
    tail = ids[-2048:]
    grams = Counter(tuple(tail[i:i+16]) for i in range(max(0, len(tail)-15)))
    total = sum(grams.values())
    return dict(tail_repeated_16gram_fraction=(sum(n-1 for n in grams.values()) / max(1,total)),
                most_common_16gram_count=max(grams.values(), default=0))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model')
    p.add_argument('--label')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if not a.model:
        import pyarrow.parquet as pq
        manifest = json.loads((ROOT/'reference_study.json').read_text())
        files = manifest['validation']['science']
        selected = [files[0], files[2], files[3], files[-1]]
        rows = []
        for file in selected:
            data = pq.read_table(file).to_pylist()
            for index in sorted(random.Random(42).sample(range(len(data)), 2)):
                item = data[index]
                rows.append(dict(file=file, row_index=index, prompt=item['prompt'],
                                 ground_truth=item.get('reward_model', {})))
        (a.output/'samples.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        models = dict(base=manifest['base_model'], math50=str(ROOT/'sdpo/hf_models/01-math-raw'),
                      science50=str(ROOT/'sdpo/hf_models/02-science-raw'))
        for label, model in models.items():
            subprocess.run([sys.executable, __file__, '--output', str(a.output), '--model', model, '--label', label], check=True)
        results = [json.loads((a.output/(label+'.summary.json')).read_text()) for label in models]
        (a.output/'summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print('PROBE COMPLETE', json.dumps(results), flush=True)
        return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    samples = json.loads((a.output/'samples.json').read_text())
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    prompts = [tok.apply_chat_template(x['prompt'], tokenize=False, add_generation_prompt=True) for x in samples]
    generation = json.loads((Path(a.model)/'generation_config.json').read_text())
    eos = generation['eos_token_id']
    eos = eos if isinstance(eos, list) else [eos]
    llm = LLM(model=a.model, tensor_parallel_size=1, dtype='bfloat16', max_model_len=12288,
              gpu_memory_utilization=0.85, enforce_eager=True, max_num_seqs=8,
              seed=0, trust_remote_code=True, generation_config='vllm')
    config = dict(model=a.model, eos_token_ids=eos, tokenizer_eos=tok.eos_token_id,
                  max_tokens=8192, top_p=0.95, seed=0, repetition_penalty=1.0)
    (a.output/(a.label+'.config.json')).write_text(json.dumps(config, indent=2))
    summaries = []
    with (a.output/(a.label+'.jsonl')).open('w') as stream:
        for name, temp in [('greedy',0.0), ('sample',0.6)]:
            params = SamplingParams(n=1, temperature=temp, top_p=0.95 if temp else 1.0,
                                    top_k=-1, max_tokens=8192, seed=0,
                                    repetition_penalty=1.0, stop_token_ids=eos, ignore_eos=False)
            outputs = llm.generate(prompts, params)
            records = []
            for sample, prompt, output in zip(samples, prompts, outputs):
                out = output.outputs[0]
                record = dict(label=a.label, decoding=name, **sample, rendered_prompt=prompt,
                              text=out.text, token_ids=list(out.token_ids), length=len(out.token_ids),
                              finish_reason=out.finish_reason, stop_reason=out.stop_reason,
                              has_boxed=bool(re.search(r'\\boxed\s*\{',out.text)),
                              has_answer_tag=bool(re.search(r'<answer>\s*[A-D]\s*</answer>',out.text)),
                              **repetition(out.token_ids))
                stream.write(json.dumps(record, ensure_ascii=False)+'\n')
                stream.flush()
                records.append(record)
            summary = dict(label=a.label, decoding=name, count=len(records),
                           length_stops=sum(r['finish_reason']=='length' for r in records),
                           mean_length=sum(r['length'] for r in records)/len(records),
                           mean_tail_repeat=sum(r['tail_repeated_16gram_fraction'] for r in records)/len(records),
                           max_16gram_count=max(r['most_common_16gram_count'] for r in records),
                           boxed=sum(r['has_boxed'] for r in records))
            summaries.append(summary)
            print('PROBE RESULT', json.dumps(summary), flush=True)
    (a.output/(a.label+'.summary.json')).write_text(json.dumps(summaries, indent=2))

if __name__ == '__main__':
    main()
