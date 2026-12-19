"""Read mean@8 evaluation results for the matching domain and checkpoint."""

from collections import defaultdict
import csv
import json
from math import fsum
from pathlib import Path
import sys

DATASETS = {"math": {"math": "AIME", "aime24": "AIME", "aime25": "AIME", "math500": "Math500"},
            "science": {"gpqa": "GPQA", "sciknoweval": "SciKnowEval"}, "tool": {"tooluse": "ToolUse"}}
EXPECTED_QUESTIONS = {"AIME": 60, "Math500": 500, "GPQA": 198, "SciKnowEval": 434, "ToolUse": 68}


def read_scores(key, paths):
    stage = key.split("_", 1)[0]
    datasets = DATASETS[stage]
    picked = defaultdict(list)
    checkpoints = set()
    for file in map(Path, paths):
        payload = json.loads(file.read_text())
        if isinstance(payload, list):
            payload, = payload
        assert payload["responses_per_question"] == 8 and payload["sampling_fraction"] == 1, file
        invocation = file.with_name("invocation.json").read_text()
        assert "data.max_response_length=8192" in invocation, file
        checkpoint, = [line.split("=", 1)[1].strip('\", ') for line in invocation.splitlines()
                       if "actor_rollout_ref.model.path=" in line]
        checkpoints.add(checkpoint)
        metrics = payload.get("metrics", payload)
        for field, dataset in datasets.items():
            metric = f"val-aux/{field}/score/mean@8"
            if metric in metrics:
                count = payload["questions_by_source"][field]
                picked[dataset].append((100 * metrics[metric], count, str(file)))
    checkpoint, = checkpoints
    assert set(picked) == set(datasets.values()), (key, dict(picked))
    for dataset, rows in picked.items():
        count = sum(row[1] for row in rows)
        assert count == EXPECTED_QUESTIONS[dataset], (key, dataset, count)
        yield dict(key=key, dataset=dataset, score_mean8=fsum(score * n for score, n, _ in rows) / count,
                   num_questions=count, checkpoint=checkpoint, score_source=" + ".join(row[2] for row in rows))


if __name__ == "__main__":
    paths_by_key = json.loads(Path(sys.argv[1]).read_text())
    rows = [row for key, paths in paths_by_key.items() for row in read_scores(key, paths)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
