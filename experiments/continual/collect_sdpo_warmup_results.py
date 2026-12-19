"""Build original and format-relaxed task-by-task retention matrices on CPU."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import signal

from rescore_warmup_formats import relaxed_answer, strict_box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    from math_verify import parse, verify

    def timeout(*_):
        raise TimeoutError('Verification timeout')
    signal.signal(signal.SIGALRM, timeout)
    errors = Counter()
    @lru_cache(maxsize=50000)
    def parsed(text):
        return parse(text)
    @lru_cache(maxsize=100000)
    def equal(pred, gold):
        if not pred: return False
        if pred == gold: return True
        try:
            signal.alarm(3)
            return bool(verify(parsed(gold), parsed(pred)))
        except Exception as exc:
            errors[type(exc).__name__] += 1
            return False
        finally:
            signal.alarm(0)
    rows = []
    stages = ['01-math', '02-science', '03-tool', '04-code']
    for arm, parent in [('w0', args.root / 'evaluation/test'),
                        ('w10_reference', args.root / 'evaluation/reference_w10')]:
        for index, stage in enumerate(stages):
            directory = parent / ('SDPO-CL-' + stage)
            metrics = json.loads((directory / '0.metrics.json').read_text())
            counts = defaultdict(Counter)
            total = 0
            with (directory / '0.jsonl').open() as stream:
                for line in stream:
                    d = json.loads(line)
                    total += 1
                    source = d['data_source']
                    row = counts[source]
                    # Code acc can be a fraction of passed test cases; keep
                    # the original metric instead of counting any pass as 1.
                    original = float(d.get('acc', d['score']))
                    relaxed = original
                    if source in ['math', 'math500']:
                        pred, kind = relaxed_answer(d['output'])
                        relaxed = int(equal(pred, str(d['gts'])))
                        row['strict_disagreements'] += int(equal(strict_box(d['output']), str(d['gts']))) != original
                        row['missing_relaxed_answer'] += not bool(pred)
                        row['recovered'] += relaxed > original
                        row['regressed'] += relaxed < original
                    row['samples'] += 1
                    row['original_score_sum'] += original
                    row['relaxed_score_sum'] += relaxed
                    row['full_successes'] += original >= 1.0 - 1e-12
                    row['incorrect_format'] += int(d.get('incorrect_format', 0))
                    row['truncated'] += int(d.get('truncated', 0))
            assert total == metrics['num_samples'], (directory, total, metrics['num_samples'])
            for source, count in sorted(counts.items()):
                mean = count['original_score_sum']/count['samples']
                key = f'val-core/{source}/acc/mean@8'
                if key in metrics.get('metrics', {}):
                    assert abs(mean-metrics['metrics'][key]) < 1e-10, (directory, source)
                rows.append(dict(arm=arm, stage_index=index, stage=stage, source=source,
                                 accuracy=mean,
                                 relaxed_accuracy=count['relaxed_score_sum']/count['samples'], **count))
    baselines = {}
    for row in rows:
        key = row['arm'], row['source']
        baseline = baselines.setdefault(key, row)
        row['forgetting_from_first_boundary'] = baseline['accuracy']-row['accuracy']
        row['relaxed_forgetting_from_first_boundary'] = baseline['relaxed_accuracy']-row['relaxed_accuracy']
    out = args.root / 'analysis'
    out.mkdir(exist_ok=True)
    (out / 'retention_matrix.json').write_text(json.dumps(dict(rows=rows, verification_errors=dict(errors)), indent=2)+'\n')
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (out / 'retention_matrix.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    comparisons = []
    sources = sorted({row['source'] for row in rows})
    for source in sources:
        pair = {arm:[row for row in rows if row['arm']==arm and row['source']==source]
                for arm in ['w0', 'w10_reference']}
        assert all(pair.values()), source
        assert [r['stage_index'] for r in pair['w0']] == [r['stage_index'] for r in pair['w10_reference']]
        comparison = dict(source=source, acquisition_stage=pair['w0'][0]['stage'],
                          has_subsequent_training=pair['w0'][0]['stage_index'] < len(stages)-1)
        for arm, arm_rows in pair.items():
            for metric in ['accuracy', 'relaxed_accuracy']:
                comparison[f'{arm}_acquisition_{metric}'] = arm_rows[0][metric]
                comparison[f'{arm}_final_{metric}'] = arm_rows[-1][metric]
                comparison[f'{arm}_forgetting_{metric}'] = arm_rows[0][metric]-arm_rows[-1][metric]
        comparisons.append(comparison)
    (out / 'dataset_comparison.json').write_text(json.dumps(comparisons, indent=2)+'\n')
    with (out / 'dataset_comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    print('RETENTION MATRIX SAVED ' + str(out), flush=True)


if __name__ == '__main__':
    main()
