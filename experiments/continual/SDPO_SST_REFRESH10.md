# SDPO + SST + Refresh10

This arm uses the existing full-parameter SDPO curriculum and its reference
data, reward code, and evaluator. It implements the two-sided applied-update
projection from [SST Algorithm 1](https://arxiv.org/html/2610.22293v1#algorithm1).

| Setting | Proposed value |
| --- | --- |
| Model | Qwen3-4B-Instruct-2507, full-parameter FSDP1, 4 GPUs, rollout TP 2 |
| Stages | Math 50 → Science 50 → Tool 50 → Code 20 optimizer steps |
| Protected rank | `floor(0.99 * min(rows, cols))` for each constrained matrix |
| Projection targets | Attention q/k/v/o and MLP gate/up/down projection weights |
| Refresh | Start of each stage; after 10, 20, … completed optimizer updates if another update follows |
| Optimizer | AdamW, constant LR 1e-5, zero warmup, betas (0.9, 0.999), weight decay 0.01, grad clip 1.0 |
| Data | Reference selection, up to 3,000 candidates/stage, seed 42; Math in file order, later stages shuffled |
| Batch and rollout | Train/PPO mini-batch 32, micro-batch 1/GPU, PPO epochs 1, rollouts 4, prompt/response budgets 2,048/2,048 |
| SDPO | Distillation alpha 0.5, top-k 100 with tail, teacher init alpha 1.0, EMA update rate 0.05 |
| Full test | All tasks seen so far at each stage boundary, 8 responses/question, temperature 0.6, top-p 0.95, response budget 8,192 |

AdamW computes moments from the usual clipped gradient. SST projects the
entire proposed weight increment, including decoupled decay, and applies
the free-to-free block with no norm rescaling. Embeddings, the language head,
biases, and norms receive ordinary AdamW updates. The implementation uses
FP32 reduced SVD and distributes matrices across FSDP ranks, with bases
cached on CPU between updates. The paper's reported Gram-eigendecomposition
timings do not apply to this implementation.

Each arm starts Math from the common base. At each boundary export that arm's
actor to HF, run the reference full test, and use the exported actor as the
next stage's student and initial EMA teacher. Reinitialize the optimizer at
each stage. Compare mean@8 by benchmark and stage, including current-task
score and each earlier task's change from its own training boundary.
Compare against plain SDPO at the same learning rate and test settings.
Include SDPO+SVC results when the data, initialization, step budget, and
evaluation match. This arm has no task-boundary SVC.

## Prepare and run

Set `SDPO_REFERENCE_STUDY` to the prepared plain SDPO study and
`SDPO_FULL_STUDY` to a new output directory. From the repository root in the
training environment, prepare the isolated source and audit the four configs.

```bash
export SDPO_FULL_STUDY=/path/to/new/sdpo-sst-r10-study
python3 experiments/continual/sdpo_full_50_50_50_20.py \
  --reference "$SDPO_REFERENCE_STUDY" --study-root "$SDPO_FULL_STUDY" \
  --prepare --preflight-only --sst-refresh10
cp experiments/continual/sdpo_full_50_50_50_20.py "$SDPO_FULL_STUDY/launch.py"
```

The default rank fraction can be changed at preparation with
`--sst-protection`. Add `--end-stage science` at preparation to run only
Math50 and Science50 with both boundary tests. The baseline driver also supports LR 1e-6 via a
`run_settings.json` with `{"learning_rate": "1e-6"}` in the new study directory
before preparation. Pair any such run with the plain SDPO baseline at LR 1e-6.

Verify an 11-update GPU smoke run in a separate checkpoint directory before
submitting the full experiment. Check initialization, the refresh from the
weights after update 10, step time, and peak GPU memory. Each
`SST_BASIS_TIMING` log entry reports the refresh step, per-rank SVD time,
the slowest rank's total refresh time, and cumulative stage totals.

```bash
sbatch --job-name=sdpo-sst-r10 experiments/continual/sdpo_full_50_50_50_20.sbatch
```

The study root holds the source hashes and per-stage command/config audit.
Checkpoints, exported HF models, and test metrics are under `sdpo/` in that
isolated study. Checkpoints are for evaluation and stage initialization.
Within-stage resume would require saving the active SST bases and refresh
counter.
