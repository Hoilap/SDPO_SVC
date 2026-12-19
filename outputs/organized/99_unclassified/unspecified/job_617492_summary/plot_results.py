"""Reproduce job 617492 figures and tables from the captured remote evidence."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
evidence = json.loads((ROOT / 'evidence.json').read_text())
stages = ['01-math', '02-science', '03-tool', '04-code']
datasets = ['math', 'math500', 'gpqa', 'sciknoweval', 'tooluse', 'livecodebench']
labels = ['AIME24+25', 'Math500', 'GPQA', 'SciKnowEval', 'Tooluse', 'LiveCodeBench']
matrix = np.full((4, 6), np.nan)
records = []
for i, stage in enumerate(stages):
    path = next(p for p in evidence if p.endswith(f'/evaluation/{stage}/0.metrics.json'))
    data = evidence[path]
    assert data['evaluation_kind'] == 'test' and data['sampling_fraction'] == 1.0
    assert data['responses_per_question'] == 8
    assert data['num_samples'] == 8 * sum(data['questions_by_source'].values())
    for j, dataset in enumerate(datasets):
        key = f'val-aux/{dataset}/score/mean@8'
        if key in data['metrics']:
            matrix[i, j] = data['metrics'][key] * 100
            records.append([stage, dataset, matrix[i, j], data['questions_by_source'][dataset], key, path])

with (ROOT / 'scores.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(['stage', 'dataset', 'score_percent', 'questions', 'metric', 'source'])
    writer.writerows(records)

# Task aggregates give equal weight to each benchmark in that task.
task = np.column_stack([np.mean(matrix[:, :2], axis=1), np.mean(matrix[:, 2:4], axis=1), matrix[:, 4], matrix[:, 5]])
assert np.array_equal(np.isnan(task), np.triu(np.ones((4, 4), dtype=bool), 1))
with (ROOT / 'task_matrix.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(['after_stage', 'Math', 'Science', 'Tool', 'Code'])
    for stage, row in zip(stages, task):
        writer.writerow([stage] + ['' if np.isnan(v) else v for v in row])

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'savefig.facecolor': 'white'})

def draw(values, names, filename, subtitle, groups):
    fig, ax = plt.subplots(figsize=(11.8 if len(names) == 6 else 8.7, 6.3))
    fig.subplots_adjust(left=.17, right=.88, bottom=.22, top=.80)
    cmap = plt.get_cmap('YlGnBu').copy()
    cmap.set_bad('#f1f4f8')
    im = ax.imshow(np.ma.masked_invalid(values), vmin=0, vmax=100, cmap=cmap, aspect='auto')
    ax.set_xticks(range(len(names)), names, fontsize=10)
    ax.set_yticks(range(4), ['After Math', 'After Science', 'After Tool', 'After Code'])
    ax.set_xlabel('Evaluation benchmark' if len(names) == 6 else 'Evaluation task', labelpad=14)
    ax.set_ylabel('Training boundary', labelpad=12)
    for i in range(4):
        for j in range(len(names)):
            v = values[i, j]
            ax.text(j, i, '—' if np.isnan(v) else f'{v:.2f}', ha='center', va='center',
                    color='#a0aab8' if np.isnan(v) else ('white' if v >= 60 else '#12243a'),
                    fontsize=13, fontweight='medium')
    for i, (start, width) in enumerate(groups):
        ax.add_patch(Rectangle((start-.5, i-.5), width, 1, fill=False, edgecolor='#e68a2e', linewidth=2.2, zorder=4))
    ax.set_xticks(np.arange(-.5, len(names), 1), minor=True)
    ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='both', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, cax=fig.add_axes([.91, .24, .018, .52]), label='Mean score (%)')
    fig.suptitle('Job 617492 · LoRA SDPO + SVC', fontsize=18, fontweight='bold', y=.96)
    fig.text(.5, .875, subtitle, ha='center', fontsize=10, color='#4f6074')
    fig.text(.17, .075, 'Full test · 8 responses/question · Post-SVC boundaries\nOrange outline: newly learned task · Blank: not evaluated yet', fontsize=9, color='#4f6074')
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(ROOT / f'{filename}.{extension}', dpi=220)
    plt.close(fig)

draw(task, ['Math', 'Science', 'Tool', 'Code'], 'lower_triangle_tasks',
     'Four-stage continual learning · Equal benchmark weight within Math / Science', [(i, 1) for i in range(4)])
draw(matrix, labels, 'lower_triangle_benchmarks',
     'Four training stages · Six benchmarks · score/mean@8', [(0, 2), (2, 2), (4, 1), (5, 1)])

summary = {'metric': 'val-aux/{dataset}/score/mean@8', 'unit': 'percent',
           'task_aggregation': 'equal benchmark weight within each task',
           'task_final_average': float(task[-1].mean()),
           'benchmark_final_average': float(matrix[-1].mean()),
           'first_to_final_drop_pp': {dataset: float(matrix[np.flatnonzero(~np.isnan(matrix[:, j]))[0], j] - matrix[-1, j]) for j, dataset in enumerate(datasets)},
           'task_BWT_pp': float(np.mean(task[-1, :3] - np.diag(task)[:3]))}
(ROOT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
