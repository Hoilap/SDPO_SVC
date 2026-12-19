# A4 S50 SVC Lineage Summary

All rows are from the same lineage. The Math stage is the shared Math model that `a4-s50-svc` uses as its previous model; Science, Tool, and Code continue from that chain. Values are percentages, using `score mean@8`.

| Stage | Math | Math500 | GPQA | SciKnowEval | Tool | LiveCodeBench |
|---|---:|---:|---:|---:|---:|---:|
| Math | 40.83 | 75.50 | - | - | - | - |
| Science | 31.87 | 71.12 | 51.77 | 57.81 | - | - |
| Tool | 20.00 | 58.38 | 46.65 | 61.09 | 41.73 | - |
| Code | 18.12 | 30.78 | 45.83 | 61.87 | 12.50 | 42.69 |

## Interpretation Notes

- Code row uses the completed merged result from `589465 + 592879`.
- `589465` preserved the original partial scoring before cancellation.
- `592879` completed the remaining LiveCodeBench scoring, so the Code row should be read as the final complete Code boundary.
- Raw source paths are listed in `sources.md`; table values are also available in `lineage_scores.csv`.
