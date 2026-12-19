# A4 S50 SVC Lineage Sources

This folder consolidates the linked A4 science50 SVC lineage. Values in `lineage_scores.csv` and `report.md` are percentages from `score mean@8`.

## Lineage

- Math stage is the shared math model reused by `a4-s50-svc`.
- Science, Tool, and Code stages are from `outputs/a_group_science50/study-20261106/sdpo_svc`.
- Code final result uses the completed merge of original job `589465` and resume job `592879`.

## Remote Metric Files

- Math: `/share/home/dengkn/SDPO_SVC/outputs/a_group_four_stage_w0/study-20261103/shared_math/evaluation/01-math/0.metrics.json`
- Science: `/share/home/dengkn/SDPO_SVC/outputs/a_group_science50/study-20261106/sdpo_svc/evaluation/02-science/0.metrics.json`
- Tool: `/share/home/dengkn/SDPO_SVC/outputs/a_group_science50/study-20261106/sdpo_svc/evaluation/03-tool/0.metrics.json`
- Code final: `/share/home/dengkn/SDPO_SVC/outputs/a_group_science50/study-20261106/resume-589465-20261109/full.metrics.json`

## Job Notes

- `589465` / `a4-s50-svc`: original run, cancelled after preserving 1480/1660 evaluated questions and 11840 score samples.
- `592879` / `a4-s50-svc-resume`: completed the remaining 180 LiveCodeBench questions and produced the final merged score file.

## Final Score File

- `/share/home/dengkn/SDPO_SVC/outputs/a_group_science50/study-20261106/resume-589465-20261109/full-scores.jsonl`
