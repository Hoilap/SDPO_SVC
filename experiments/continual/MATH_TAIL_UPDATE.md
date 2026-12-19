# Math tail update / Science trivial SDPO

Implementation and scripts are prepared; no training is submitted automatically.
The starting configuration inherits `math_warmup_ab.py` (the 3,000-candidate pilot),
not the full-dataset profile or the later constant-LR budget experiment.

| Setting | Value |
| --- | --- |
| Model | Qwen3-4B-Instruct-2507, full parameter tuning |
| Curriculum | base -> Math -> Science, no SVC at either boundary |
| Groups | A: gamma=1.1; B: gamma=1.25 |
| Principal rank | 32 (proposed, configurable with `--rank`) |
| Matrix scope | All trainable 2D matrices, including embeddings/head; vectors unchanged |
| Training budget | 3,000 candidates before prompt filtering, 93 steps/stage, one epoch |
| Optimizer | AdamW, LR=1e-5, betas=(0.9,0.999), eps=1e-8, decay=0.01 |
| LR schedule | Constant after 10-step linear warmup in each stage |
| Batch | train/mini=32, micro=1/GPU, PPO epochs=1 |
| Rollout | n=4, prompt/response budgets=2048/2048 |
| Seeds | data/actor/ref=42, rollout inherits 0 |
| Data order | Math first 3,000, unshuffled; Science seeded 3,000 selection, shuffled |
| SDPO | alpha=0.5, teacher init=1.0, EMA rate=0.05, top-k=100 |
| Hardware | 1 node, 4 GPUs, rollout TP=2, 24 CPUs, 460000 MB RAM |
| Math refresh/correction | Fixed K=10, independent of total training steps |
| First correction | Update 10 using SVD of W9-W0; updates 1..9 ordinary SDPO |
| Later SVD/correction | Updates 20,30,40,50,60,70,80,90; all other updates ordinary SDPO |
| Science | Original SDPO/torch.optim.AdamW, freshly initialized optimizer/teacher from Math model |
| Evaluation checkpoints | Math 93; Science 10,33,66,93 |
| Evaluation | Full AIME24, AIME25, MATH500, four SciKnowEval test subjects, GPQA Diamond |
| Evaluation sampling | 8 responses/question, temperature=0.6, top-p=0.95, max response=8192 |

Rank and matrix scope need experiment-owner confirmation. Exact reduced SVD
(`torch.linalg.svd`, FP32) is used, not a randomized approximation. With embeddings
and head included, SVD can be expensive; no production GPU timing is claimed.

`W0` is captured once before the first Math optimizer update and stored as CPU
shards. FSDP1 flattened shards are all-gathered to reconstruct complete matrices.
U/V bases live on CPU; SVD and correction run only at multiples of 10. Each
matrix is assigned to one rank for SVD. Ranks compute their assigned matrices
in parallel and broadcast batches of the retained bases before correction.
Rank 0 logs each matrix's SVD duration and owner and the refresh wall time
(gather, decomposition, broadcast, and CPU caching). The summed SVD durations
measure computation across owners. They exclude communication, CPU transfers
and projection.

The ordinary AdamW step updates momentum using the original gradients and
performs decoupled decay. The adaptive increment D is reconstructed analytically
from the updated first/second moments and LR; the correction `D_star-D` is then
added to the parameter. Thus no rounded weight difference or decay term enters
the projection. This is algebraically equivalent to applying decay plus D_star,
up to FP32 accumulation rounding. Gamma=1 and all updates outside the correction steps execute the
ordinary AdamW update unchanged. Norm matching is per complete matrix.
Zero updates remain zero; a zero cumulative delta uses empty principal bases
(no identifiable principal directions). Nonfinite inputs/results stop training.

Only the single-node FSDP1 FULL_SHARD layout with `use_orig_params=False` is
supported by this launcher. The optimizer relies on FSDP flat-parameter metadata;
FSDP2, hybrid process groups, LoRA and checkpoint resume are outside this run.
Resume is rejected because checkpoints do not contain W0/basis state.

Validation covers projection against the explicit two-sided projector, matrix
norm equality, unchanged Adam moments, separate decay, fixed W0, refresh caching,
zero/nonfinite cases, two-process sharded updates, and a real FSDP1 CPU
forward/backward lifecycle. GPU SVD latency and the production dataset/model
preflight still need the training environment. Focused tests:

```bash
pytest tests/utils/test_tail_adamw.py -q
```

Preview locally without Torch or datasets:

```bash
python3 -m experiments.continual.math_tail_update --gamma 1.1 --dry-run
python3 -m experiments.continual.math_tail_update --gamma 1.25 --dry-run
```

Preflight in the training environment (checks Hydra configuration, model and datasets):

```bash
python3 -m experiments.continual.math_tail_update --gamma 1.1 --preflight-only
```

After configuration confirmation, submit the two arms sequentially with an array:

```bash
mkdir -p logs
sbatch --array=0-1%1 experiments/continual/math_tail_update.sbatch
```

Or submit individually using `--gamma 1.1` / `--gamma 1.25`. Optional path overrides
are `--base-model`, `--eval-data-root`, `--gpqa`, and `--output-root`. Benchmark
defaults follow the existing warmup pilot paths and must pass preflight on manager.
`--lr-warmup 0` is available if the intended reference is the no-warmup experiment;
the proposed default is 10 for both arms and both stages.

Outputs: `outputs/math_tail_update/gamma<G>-r<R>-seed<S>/<job-id>/`.
`provenance.json` records resolved configs, source/data hashes and science sample
indices. `math_tail_metrics.jsonl` records each matrix SVD time, refresh steps and
cumulative SVD seconds; `math.log` is the complete authoritative worker log.
`metrics_by_step.json` contains results at the five saved boundaries and serves
as the Science mathematics retention and Science task score curves. AIME24 and
AIME25 are evaluated separately to avoid pooling their shared `math` reward key.
Science checkpoint evaluations are performed after Science training completes;
they measure the saved intermediate models, without adding online test feedback.

## Continue from completed Math

`math_tail_continue.sbatch` reuses the saved Math models from A=`588758` and
B=`588596`. It first completes their full tests, then runs the unchanged Science
commands and evaluates Science checkpoints 10/33/66/93. It verifies parent data
and training source hashes, writes into a new output root, and never retrains
Math or changes its optimizer state. Parent checkpoints and SVD logs stay in place.

The evaluation helper sets `data.gen_batch_size=1` for the unused training loader
created even in `val_only` mode. This fixes empty drop-last loaders on 30-question
AIME benchmarks while keeping the full validation set, validation batch and all
eight responses per question unchanged.

```bash
sbatch --array=0-1%1 experiments/continual/math_tail_continue.sbatch \
  --output-root /share/home/dengkn/SDPO_SVC/outputs/math_tail_continue
```
