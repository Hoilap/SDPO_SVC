"""CPU endpoint comparison of constant-LR and warmup Math -> Science runs."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import signal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--constant-root', type=Path, required=True)
    parser.add_argument('--warmup-root', type=Path, required=True)
    parser.add_argument('--extractor', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('format_extractor', args.extractor)
    extraction = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extraction)
    from math_verify import parse, verify

    errors = Counter()
    def timeout(*_):
        raise TimeoutError('Math verification timeout')
    signal.signal(signal.SIGALRM, timeout)

    @lru_cache(maxsize=50000)
    def parsed(text):
        return parse(text)

    @lru_cache(maxsize=100000)
    def equivalent(pred, gold):
        if not pred:
            return False
        if pred == gold:
            return True
        try:
            signal.alarm(3)
            return bool(verify(parsed(gold), parsed(pred)))
        except Exception as exc:
            errors[type(exc).__name__] += 1
            return False
        finally:
            signal.alarm(0)

    result, prompt_sets = {}, {}
    for arm, root in [('constant', args.constant_root), ('warmup', args.warmup_root)]:
        result[arm] = {}
        for stage in ['after_math', 'science_step_93']:
            directory = root / 'evaluation' / stage
            archive = directory / '0.jsonl.gz'
            metrics = json.loads((directory / '0.metrics.json').read_text())
            counts, prompts = defaultdict(Counter), defaultdict(set)
            total = 0
            with gzip.open(archive, 'rt') as stream:
                for line in stream:
                    d = json.loads(line)
                    total += 1
                    source = d['data_source']
                    row = counts[source]
                    original = float(d.get('acc', d['score']))
                    scores = dict(original=original)
                    if source in ['math', 'math500']:
                        text, gold = d['output'], str(d['gts'])
                        scores.update(strict_recomputed=int(equivalent(extraction.strict_box(text), gold)),
                                      full_box=int(equivalent(extraction.last_box(text)[0], gold)),
                                      relaxed=int(equivalent(extraction.relaxed_answer(text)[0], gold)))
                        row['strict_disagreements'] += scores['strict_recomputed'] != original
                        row['recovered'] += scores['relaxed'] > original
                        row['regressed'] += scores['relaxed'] < original
                    else:
                        scores.update(full_box=original, relaxed=original)
                    row['samples'] += 1
                    row['incorrect_format'] += int(d.get('incorrect_format', 0))
                    row['truncated'] += int(d.get('truncated', 0))
                    row.update(scores)
                    prompts[source].add(hashlib.sha256((source+'\0'+d['input']).encode()).hexdigest())
            assert total == metrics['num_samples']
            sources = {}
            for source, row in counts.items():
                original_key = f'val-core/{source}/acc/mean@8'
                assert abs(row['original']/row['samples']-metrics['metrics'][original_key]) < 1e-10
                assert row['strict_disagreements'] == 0, (arm, stage, source)
                sources[source] = dict(counts=dict(row), questions=len(prompts[source]),
                    accuracy={k:row[k]/row['samples'] for k in ['original', 'full_box', 'relaxed']})
            prompt_sets[arm, stage] = prompts
            result[arm][stage] = dict(archive=str(archive), archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), sources=sources)
            print('SCORED '+arm+' '+stage+' '+json.dumps({k:v['accuracy'] for k,v in sources.items()}), flush=True)
    for stage in ['after_math', 'science_step_93']:
        assert prompt_sets['constant', stage] == prompt_sets['warmup', stage]
    comparisons = {}
    for source in ['math', 'math500']:
        comparisons[source] = {}
        for arm in ['constant', 'warmup']:
            before = result[arm]['after_math']['sources'][source]['accuracy']
            after = result[arm]['science_step_93']['sources'][source]['accuracy']
            comparisons[source][arm] = {k:dict(after_math=before[k], after_science=after[k],
                forgetting=before[k]-after[k]) for k in before}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(results=result, comparisons=comparisons,
        verification_errors=dict(errors), matched_prompt_sets=True,
        extractor_sha256=hashlib.sha256(args.extractor.read_bytes()).hexdigest()), indent=2)+'\n')
    print('COMPARISON SAVED '+str(args.output), flush=True)


if __name__ == '__main__':
    main()
