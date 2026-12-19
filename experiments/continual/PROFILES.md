# Continual training profiles

Submit one thin profile entry point from the repository root.  All three call
the shared `run_sdpo_svc_cl.sh` engine, so dataset preparation, validation,
checkpoint export, and SVC logic remain in one place.

| Script | Per-task training data | Training schedule | Output root |
| --- | --- | --- | --- |
| `smoke.sh` | At most 128 candidates | 2 optimizer updates | `outputs/sdpo_svc_cl_smoke/<job-id>` |
| `try.sh` | At most 3,000 candidates | Full one-epoch settings | `outputs/sdpo_svc_cl_try/<job-id>` |
| `full.sh` | Manifest-defined full data | Full one-epoch settings | `outputs/sdpo_svc_cl` |
| `grpo_try.sh` | At most 3,000 candidates | Full one-epoch GRPO settings | `outputs/grpo_cl_try/<job-id>` |

All profiles use an actor PPO micro batch size of 1 per GPU.  Try and full keep
their global and PPO mini batch sizes at 32, using gradient accumulation to
reduce peak GPU memory.
Each job reserves 24 CPU cores while Ray advertises 24 to leave room for agent
and gRPC threads. Native numerical libraries use two threads inside the Ray
training command; the subsequent CPU SVC step keeps its normal parallelism.

```bash
sbatch experiments/continual/smoke.sh
sbatch experiments/continual/try.sh
sbatch experiments/continual/full.sh
sbatch experiments/continual/grpo_try.sh
```

`grpo_try.sh` runs plain GRPO without self-distillation or SVC. Every stage
selects the first 3,000 rows in file order before filtering overlong prompts,
so at most 3,000 rows contribute training examples. It disables pre-training validation. Training validation samples a fixed 10%
per source (seed 42), every 23 optimizer steps by default and at the final step.
Every task exports its checkpoint, then runs a separate full test before the
next task. Plain SDPO/GRPO test the raw boundary; SDPO-SVC tests the calibrated
boundary. `sdpo_try.sh` runs plain SDPO with the same try data cap.

Both continual and tail-causal use `evaluate_stage.py` for full tests: no
sampling, no prompt-length filtering, eight responses per question. The test
prompt budget is computed from every input prompt. Valid uses eight responses
per question too (smoke retains its one-response setting). Artifacts live under
`evaluation/valid/` and `evaluation/test/`; metric files record question counts,
response counts, sampling fraction and evaluation kind separately.


The 3,000-row try cap is applied independently to math, science, tool, and
code before prompt-length filtering.  It never enlarges a smaller manifest
dataset.  Environment overrides such as `START_TASK`, `END_TASK`,
`INITIAL_CONTINUAL_MODEL`, and `SVC_DEVICES` continue to work normally.

Use `bash experiments/continual/<profile>.sh --dry-run` to inspect resolved
commands or `--preflight` to validate data without loading a model.
