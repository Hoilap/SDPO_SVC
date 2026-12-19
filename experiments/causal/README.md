# Tail-direction causal experiment

Scientific design: [PLAN.md](PLAN.md).

Progress reports and validation investigations: [research progress](../../docs/research_progress/README.md).

The runner enforces `data.train_max_samples <= 3000` for both Math and Science.
The default is one paired seed (`SEED=42`) and no SVC.

In-training validation (periodic and final) uses a fixed 10%
subset of each `data_source`, rounded up, with sampling seed 42. Sampling occurs
after sample limits and prompt filtering, and the same subset is reused across
steps and arms. Custom datasets without source metadata use a global 10% subset.
Standalone `eval-math` and `eval-science` (`trainer.val_only=True`) retain the full
configured test set. Subset metrics must not be compared directly with older
full-test metrics. Already running Python processes retain their previous behavior.
The causal training runner disables step-0 validation and skips periodic checks
less than one validation interval before the final step. For 93 steps with an
interval of 23, validation runs at steps 23, 46, 69, and 93 (not 92).
Training validation generates 8 responses per prompt (metrics up to @8).
The trainer also caps in-training validation at 8 for previously queued script
snapshots. Standalone evaluation retains `VAL_ROLLOUT_BATCH_SIZE` (default 16).

## Preflight

```bash
bash experiments/causal/run.sh all --dry-run
python3 experiments/causal/prepare_manifest.py \
  --output-dir outputs/causal_tail_seed1/preflight/data
```

The preparation command validates the already prepared train/test Parquet
files and normalizes AIME, MATH-500, GPQA and LiveCodeBench for the common verl
evaluation schema. It never adds evaluation data to training.

## Run by stage

Use the same absolute `OUTPUT_ROOT` for every submitted stage:

```bash
export OUTPUT_ROOT=/users/$USER/SDPO/outputs/causal_tail_seed1/seed42

bash experiments/causal/run.sh prepare
sbatch --export=ALL,OUTPUT_ROOT="$OUTPUT_ROOT" experiments/causal/run.sh math
sbatch --export=ALL,OUTPUT_ROOT="$OUTPUT_ROOT" experiments/causal/run.sh surgery
sbatch --export=ALL,OUTPUT_ROOT="$OUTPUT_ROOT" experiments/causal/run.sh eval-math
sbatch --export=ALL,OUTPUT_ROOT="$OUTPUT_ROOT" experiments/causal/run.sh science
sbatch --export=ALL,OUTPUT_ROOT="$OUTPUT_ROOT" experiments/causal/run.sh eval-science
bash experiments/causal/run.sh summary
```

Submit a stage only after its predecessor succeeds. Alternatively, one long
allocation can execute everything sequentially:

```bash
sbatch --export=ALL,OUTPUT_ROOT="$OUTPUT_ROOT" experiments/causal/run.sh all
```

If the SDPO-Math final checkpoint was interrupted, restart only that run while
keeping the completed GRPO-Math output and archiving the previous SDPO-Math
checkpoint and validation artifacts:

```bash
sbatch --export=ALL,OUTPUT_ROOT="$OUTPUT_ROOT" \
  experiments/causal/run.sh math-sdpo
```

The incomplete checkpoint and its validation output are moved under
`incomplete_attempts/` before the affected arm restarts.

To submit SDPO-Math and every subsequent GPU stage as one dependency chain:

```bash
bash experiments/causal/submit_from_sdpo_math.sh "$OUTPUT_ROOT"
```

The helper refuses to submit if another `tail-causal` job is active. It prints
the command for building the final summary after the last evaluation finishes.

Useful safe overrides include `BASE_MODEL`, `SEED`, `TRAIN_SAMPLE_LIMIT`
(values above 3000 are rejected), `TAIL_DEVICE`, and `WANDB_MODE`.

## Resume completed training or evaluation

If training saved a complete FSDP checkpoint before validation failed, export
that checkpoint without retraining:

```bash
sbatch experiments/causal/merge_saved_checkpoint.sh \
  "$OUTPUT_ROOT/checkpoints/tail-seed1-SDPO-Math/global_step_93/actor" \
  "$OUTPUT_ROOT/math_hf/sdpo_full"
```

Use absolute paths. The merge checks all model shards, validates that the
exported model and tokenizer load on CPU, and refuses to overwrite an existing
target. Failed merges retain their staging directory for inspection.

For evaluation interrupted between arms, reuse the same output root and
configuration:

```bash
sbatch --export=ALL,OUTPUT_ROOT="$OUTPUT_ROOT",SKIP_COMPLETED_EVAL=1 \
  experiments/causal/run.sh eval-math
```

Completed arms are skipped after validating their metric JSON. An incomplete
arm restarts from its first validation batch. Existing metrics do not record a
configuration fingerprint, so do not enable skipping after changing the model,
datasets or evaluation settings. `run.sh` requests unlimited walltime (`--time=0`),
subject to cluster limits. Previously submitted jobs retain their submitted
time limits and dependencies until explicitly updated in Slurm.

## Outputs

- `data/dataset_manifest.json`: exact train/evaluation inputs;
- `math_hf/`: original GRPO/SDPO checkpoints after Math;
- `tail_arms/manifest.json`: derived checkpoint paths and per-matrix SVD stats;
- `science_hf/`: four final continuation checkpoints;
- `evaluation/`: raw validation samples and metric JSON files;
- `summary/scores.csv`: selected per-dataset scores;
- `summary/contrasts.json`: tail effects, method gaps and interactions.

## Validation and stage tests

Training uses a fixed source-stratified 10% validation subset (seed 42), with
eight responses per question and a default interval of 23 updates. Each trained
Math/Science boundary and each surgery arm uses the shared
`experiments/continual/evaluate_stage.py` full test: every evaluation row is kept,
including long prompts, with eight responses per question. Output paths separate
`evaluation/valid/` from `evaluation/test/`; summaries consume the test directory.
Historical files outside these directories retain their original sampling policy.
