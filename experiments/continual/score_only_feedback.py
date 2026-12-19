"""Preserve the existing reward function while journaling numeric scores only."""

from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path

from verl.utils.reward_score.feedback import compute_score as original_compute_score


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    result = original_compute_score(data_source, solution_str, ground_truth, extra_info)
    info = extra_info or {}
    index = int(info['resume_evaluation_question_index'])
    numeric = {}
    for key, value in result.items():
        if hasattr(value, 'item'):
            value = value.item()
        if isinstance(value, (int, float, bool)):
            assert math.isfinite(value), (key, value)
            numeric[key] = value
    numeric['reward'] = float(result['score'])
    destination = Path(os.environ['SCORE_ONLY_JOURNAL'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    # The existing evaluator scores synchronously. Locking also protects against
    # an accidental second writer; no generated text is written here.
    with destination.open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        previous = Counter(json.loads(line)['evaluation_question_index'] for line in stream)
        response_index = previous[index]
        assert response_index < 8, f'Duplicate evaluation for question {index}'
        row = dict(evaluation_question_index=index, response_index=response_index,
                   batch_index=index // 8, uid=f'resumed-589465:{index}',
                   prompt_sha256=info['resume_prompt_sha256'], data_source=data_source,
                   score=float(result['score']), reward_metrics=numeric)
        stream.seek(0, os.SEEK_END)
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
        fcntl.flock(stream, fcntl.LOCK_UN)
    return result
