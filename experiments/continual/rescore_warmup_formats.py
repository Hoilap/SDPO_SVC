"""CPU re-evaluation of archived answers with gold-independent extraction.

Compare original last-100-character box extraction, full-output last box,
and a conservative fallback (answer tags, explicit final answer, final math
line). Never search for the gold answer in the generated reasoning.
"""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import re
import signal


def last_box(text, flexible=False):
    pattern = r'\\(?:boxed|fbox)\s*\{' if flexible else r'\\boxed\{'
    starts = list(re.finditer(pattern, text))
    if not starts:
        return '', 'no_box'
    start = starts[-1].end()
    depth = 1
    for i in range(start, len(text)):
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                return text[start:i], 'box'
    return '', 'unclosed_box'


def strict_box(text):
    # Match the production scorer exactly: only literal \\boxed{ in the tail.
    tail = text[-100:]
    start = tail.rfind('\\boxed{')
    if start < 0:
        return ''
    return last_box(tail[start:])[0]


def clean(text):
    text = text.strip().strip('`').strip()
    text = re.sub(r'\s*(?:<\|im_end\|>|<\|endoftext\|>)\s*$', '', text)
    text = re.sub(r'^[\s:*#]+|[\s*]+$', '', text)
    text = re.sub(r'[。.]$', '', text)
    if text.startswith('$$') and text.endswith('$$'):
        text = text[2:-2].strip()
    elif text.startswith('$') and text.endswith('$'):
        text = text[1:-1].strip()
    elif text.startswith(('\\[', '\\(')) and text.endswith(('\\]', '\\)')):
        text = text[2:-2].strip()
    return text


def relaxed_answer(text):
    boxed, kind = last_box(text)
    if boxed:
        return boxed, kind
    boxed, _ = last_box(text, flexible=True)
    if boxed:
        return boxed, 'alternate_box'
    # Explicit answer tags are preferred over numerical content in reasoning.
    tags = list(re.finditer(r'<answer>\s*(.*?)\s*</answer>', text, re.I | re.S))
    if tags:
        return clean(tags[-1][1]), 'answer_tag'
    final = text.rsplit('</think>', 1)[-1]
    markers = list(re.finditer(r'(?:final\s+answer|(?:the\s+)?answer\s+is|答案(?:是|为)?)\s*(?:is\b|=|:|：)?\s*', final, re.I))
    if markers:
        rest = final[markers[-1].end():].strip()
        line = next((line.strip() for line in rest.splitlines() if line.strip()), '')
        return clean(line), 'answer_marker'
    lines = [line.strip() for line in final.splitlines() if line.strip() and line.strip() not in ['---', '```']]
    if lines:
        line = clean(lines[-1])
        # Full short mathematical line only; do not pull the last number from prose.
        if len(line) <= 240 and re.fullmatch(r'[\d\s+\-−*/^=.,(){}\[\]\\_a-zA-Z<>|%:]+', line):
            without_tex = re.sub(r'\\[a-zA-Z]+', '', line)
            if not re.search(r'[a-zA-Z]{2,}', without_tex) and re.search(r'\d', line):
                return line, 'final_math_line'
    return '', kind


def iter_archived_samples(path):
    if path.suffix == '.parquet':
        from verl.utils.rollout_storage import iter_rollout_parquet

        yield from iter_rollout_parquet(path)
        return
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    from math_verify import parse, verify

    args.output_dir.mkdir(parents=True, exist_ok=True)
    errors = Counter()
    def alarm_handler(*_):
        raise TimeoutError('math verification timeout')
    signal.signal(signal.SIGALRM, alarm_handler)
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
    summaries = {}
    examples = defaultdict(list)
    for arm, job in [('math-w0-seed42', '196419'), ('math-w10-seed42', '196420')]:
        root = args.project / 'outputs/math_warmup_ab' / arm / job / 'evaluation'
        for stage in ['after_math', 'science_step_10', 'science_step_33', 'science_step_66', 'science_step_93']:
            directory = root / stage
            path = next(
                (directory / name for name in ('0.parquet', '0.jsonl.gz', '0.jsonl') if (directory / name).is_file()),
                directory / '0.parquet',
            )
            stats = defaultdict(Counter)
            questions = defaultdict(lambda: defaultdict(Counter))
            archive_digest = hashlib.sha256(path.read_bytes()).hexdigest()
            out = args.output_dir / f'{job}-{stage}.jsonl.gz'
            with gzip.open(out, 'wt') as dst:
                for idx, d in enumerate(iter_archived_samples(path)):
                    source = d['data_source']
                    if source not in ['math', 'math500']:
                        continue
                    text, gold = d['output'], str(d['gts'])
                    original = int(d.get('acc', d['score']) > 0)
                    strict = strict_box(text)
                    box, box_kind = last_box(text)
                    relaxed, kind = relaxed_answer(text)
                    scores = dict(original=original, strict_recomputed=int(equivalent(strict, gold)),
                                  full_box=int(equivalent(box, gold)), relaxed=int(equivalent(relaxed, gold)))
                    row = stats[source]
                    row['n'] += 1
                    row.update(scores)
                    row['strict_disagreements'] += scores['strict_recomputed'] != original
                    row['original_format_errors'] += int(d.get('incorrect_format', 0))
                    row['strict_missing'] += not bool(strict)
                    row['full_box_missing'] += not bool(box)
                    row['relaxed_missing'] += not bool(relaxed)
                    row['truncated'] += int(d.get('truncated', 0))
                    row['box_recovered'] += scores['full_box'] > original
                    row['relaxed_recovered'] += scores['relaxed'] > original
                    row['relaxed_regressed'] += scores['relaxed'] < original
                    row[f'extraction_{kind}'] += 1
                    qid = hashlib.sha256((source + '\0' + d['input']).encode()).hexdigest()
                    q = questions[source][qid]
                    q['n'] += 1
                    q.update(scores)
                    record = dict(line=idx, question=qid, source=source, gold=gold, strict_pred=strict,
                                  full_box_pred=box, relaxed_pred=relaxed, extraction=kind, **scores)
                    dst.write(json.dumps(record, ensure_ascii=False) + '\n')
                    category = ('recovered_box' if scores['full_box'] > original else
                                'recovered_fallback' if scores['relaxed'] > original else
                                'regressed' if scores['relaxed'] < original else
                                'unresolved_format' if not original and not strict else None)
                    if category:
                        key = f'{job}/{stage}/{source}/{category}'
                        if len(examples[key]) < 6:
                            examples[key].append(dict(record, prompt=d['input'], output=text))
            result = {}
            metrics = json.loads((root / stage / '0.metrics.json').read_text())['metrics']
            for source, row in stats.items():
                rates = {k: row[k]/row['n'] for k in ['original', 'strict_recomputed', 'full_box', 'relaxed']}
                expected = metrics[f'val-core/{source}/acc/mean@8']
                assert abs(rates['original'] - expected) < 1e-10, (job, stage, source, rates, expected)
                result[source] = dict(counts=dict(row), accuracy=rates,
                                      unique_prompts=len(questions[source]),
                                      solved_prompts={method:sum(q[method] > 0 for q in questions[source].values())
                                                      for method in rates})
            summaries[f'{job}/{stage}'] = dict(archive=str(path), archive_sha256=archive_digest, sources=result)
            print(json.dumps(dict(stage=f'{job}/{stage}', result=result)), flush=True)
            (args.output_dir / 'summary.json').write_text(json.dumps(dict(results=summaries, verification_errors=dict(errors)), indent=2)+'\n')
    (args.output_dir / 'review_examples.json').write_text(json.dumps(dict(examples), indent=2, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
