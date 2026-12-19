# Git-synchronised organized-output index

Git tracks experiment manifests, stage indexes, analysis scripts, Markdown summaries and compact result tables under `outputs/organized/`. The historical layout manifests in `outputs/` are tracked alongside them.

Checkpoints, model exports, training and evaluation datasets, per-sample rollouts, logs, archives and full spectrum dumps are stored on the shared filesystem. This import uses a 1 MiB limit per file. Git ignore rules match paths, so review the size of new result files before adding them.

The `inventories/*.manager.csv` files record the shared filesystem's paths before this Git sync. Where the original manager submission and the local run record differ, `submission.manager.json` preserves the manager record.

- `experiments/cross/lr1e-6__math50-code20__20261210` is the multi-method GRPO/SDPO/RLCSD LR=1e-6 bundle.
- `comparisons/references/lcb_stage3_compare_762746` is the completed GRPO/SDPO stage-3 LiveCodeBench reference comparison.
