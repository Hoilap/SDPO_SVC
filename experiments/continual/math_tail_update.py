"""Paired Math tail-update -> trivial Science SDPO experiments (no SVC)."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from experiments.continual.math_warmup_ab import digest, training_command, validate_model


SCIENCE_STEPS = [10, 33, 66, 93]


def replace(command, changes):
    result = list(command[:5])
    remaining = dict(changes)
    for item in command[5:]:
        key, value = item.split("=", 1)
        result.append(key + "=" + str(remaining.pop(key, value)))
    result.extend(key + "=" + str(value) for key, value in remaining.items())
    return result


def build_commands(project, root, base, math_train, science_train, math_eval, validation,
                   gamma, rank, seed=42, lr_warmup=10):
    math_model = root / "hf_models/01-math"
    commands = {}
    for stage, initial, files, val in [
        ("math", base, math_train, math_eval),
        ("science", math_model, science_train, validation),
    ]:
        command = training_command(project, root, stage, initial, files, val, seed, lr_warmup)
        changes = {
            "trainer.group_name": "math-tail-update",
            "trainer.experiment_name": f"tail-g{gamma}-r{rank}-seed{seed}-{stage}",
            # Save all evaluation points, then evaluate the saved model at each
            # point with identical full held-out tests. No test-driven training.
            "actor_rollout_ref.actor.strategy": "fsdp",
            "actor_rollout_ref.actor.fsdp_config.use_orig_params": "False",
            "actor_rollout_ref.actor.fsdp_config.reshard_after_forward": "True",
            "actor_rollout_ref.model.lora_rank": "0",
        }
        if stage == "math":
            changes.update({
                "actor_rollout_ref.actor.optim.optimizer": "TailAdamW",
                "actor_rollout_ref.actor.optim.optimizer_impl": "verl.utils.tail_adamw",
                "actor_rollout_ref.actor.optim.override_optimizer_config":
                    json.dumps(dict(tail_rank=rank, tail_gamma=gamma, tail_interval=10))
                    .replace('"', ''),
            })
        commands[stage] = replace(command, changes)
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=float, choices=[1.1, 1.25], required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr-warmup", type=int, default=10)
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--eval-data-root", type=Path)
    parser.add_argument("--gpqa", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/math_tail_update"))
    parser.add_argument("--dry-run", action="store_true", help="Print commands without loading ML dependencies/data")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.rank < 1 or not 0 <= args.lr_warmup < 93:
        parser.error("rank must be positive and LR warmup must be in [0, 92]")
    project = Path.cwd().resolve()
    base = (args.base_model or project / "../model/Qwen3-4B-Instruct-2507").resolve()
    eval_root = (args.eval_data_root or project / "outputs/sdpo_cl_try/124450/eval_data").resolve()
    gpqa = (args.gpqa or project / "outputs/causal_tail_seed1/118343/data/normalized/gpqa_diamond.parquet").resolve()
    job = os.environ.get("SLURM_JOB_ID", "preview")
    root = args.output_root.resolve() / f"gamma{args.gamma}-r{args.rank}-seed{args.seed}" / job
    math_train = [str(project / "datasets/cl/math/DAPO-Math-17k/data/dapo-math-17k.parquet")]
    science_train = [str(project / "datasets/sciknoweval" / subject / "train.parquet")
                     for subject in ["biology", "chemistry", "material", "physics"]]
    math_eval = [str(eval_root / (name + ".parquet")) for name in ["aime24", "aime25", "math500"]]
    validation = math_eval + [f.replace("/train.parquet", "/test.parquet") for f in science_train] + [str(gpqa)]
    commands = build_commands(project, root, base, math_train, science_train, math_eval, validation,
                              args.gamma, args.rank, args.seed, args.lr_warmup)
    print(json.dumps(dict(gamma=args.gamma, rank=args.rank, interval=10, original_steps=list(range(1, 10)),
        svd_and_correction_steps=list(range(10, 94, 10)), commands=commands), indent=2), flush=True)
    if args.dry_run:
        return

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from data.preflight_rl_dataset import validate_group
    import numpy as np
    import pyarrow.parquet as pq

    os.environ.update(TASK="math", EXPERIMENT="math-tail-update")
    configurations = {}
    for stage, command in commands.items():
        with initialize_config_dir(version_base=None, config_dir=str(project / "verl/trainer/config")):
            config = compose(config_name="sdpo", overrides=command[5:])
        a = config.actor_rollout_ref.actor
        assert a.strategy == "fsdp" and not a.fsdp_config.use_orig_params
        assert config.actor_rollout_ref.model.lora_rank == 0
        assert a.ppo_epochs == 1 and a.ppo_mini_batch_size == config.data.train_batch_size == 32
        assert config.trainer.total_training_steps == 93 and config.trainer.resume_mode == "disable"
        assert config.actor_rollout_ref.model.path == a.self_distillation.teacher_path
        assert config.data.shuffle == (stage == "science")
        assert a.optim.lr == 1e-5 and a.optim.lr_warmup_steps == args.lr_warmup
        if stage == "science":
            assert a.optim.optimizer == "AdamW" and a.optim.optimizer_impl == "torch.optim"
        else:
            assert a.optim.override_optimizer_config.tail_rank == args.rank
        configurations[stage] = OmegaConf.to_container(config, resolve=True)
    validate_model(base)
    validate_group("Math training", [Path(p) for p in math_train])
    validate_group("Science training", [Path(p) for p in science_train])
    validate_group("held-out evaluation", [Path(p) for p in validation])
    counts = [pq.read_metadata(p).num_rows for p in science_train]
    indices = np.random.default_rng(args.seed).choice(sum(counts), size=3000, replace=False)
    print("PREFLIGHT COMPLETE", flush=True)
    if args.preflight_only:
        return
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Submit training through Slurm")
    root.mkdir(parents=True, exist_ok=False)
    (root / "wandb").mkdir()
    os.environ.update(WANDB_MODE="offline", WANDB_DIR=str(root / "wandb"))
    sources = [Path(__file__).resolve(), project / "verl/utils/tail_adamw.py",
               project / "experiments/continual/math_tail_update.sbatch",
               project / "experiments/continual/math_warmup_ab.py",
               project / "experiments/continual/warmup_ab_train.py",
               project / "experiments/continual/warmup_ab_evaluate.py",
               project / "verl/trainer/ppo/ray_trainer.py", project / "verl/workers/actor/dp_actor.py",
               project / "verl/workers/fsdp_workers.py", project / "verl/workers/config/optimizer.py",
               project / "verl/utils/torch_functional.py", project / "verl/utils/dataset/rl_dataset.py",
               project / "verl/utils/reward_score/feedback/__init__.py",
               project / "verl/utils/reward_score/feedback/math.py"]
    sources += list((project / "verl/trainer/config").rglob("*.yaml"))
    provenance = dict(job_id=job, gamma=args.gamma, rank=args.rank, seed=args.seed, base_model=str(base),
        lr_warmup=args.lr_warmup, commands=commands, configuration=configurations,
        science_selection_indices=indices.tolist(),
        source_sha256={str(p.relative_to(project)): digest(p) for p in sources},
        data_sha256={p: digest(p) for p in math_train + science_train + validation},
        repository_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    def merge(stage, step, target):
        actor = root / "checkpoints" / stage / f"global_step_{step}/actor"
        subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                        "--local_dir", str(actor), "--target_dir", str(target)], check=True)
        validate_model(target)

    metrics = {}

    def evaluate(model, name):
        # AIME24/25 both use data_source=math for reward dispatch. Run each
        # separately so metric aggregation never silently pools the benchmarks.
        metrics[name] = {}
        for benchmark, files in [("aime24", math_eval[:1]), ("aime25", math_eval[1:2]),
                                 ("math500_science", validation[2:])]:
            target = f"{name}/{benchmark}"
            subprocess.run([sys.executable, "experiments/continual/warmup_ab_evaluate.py", "--model", str(model),
                "--name", target, "--output-root", str(root / "evaluation"), "--agent-loop-workers", "2",
                "--val-files", *files], check=True)
            metrics[name][benchmark] = json.loads((root / "evaluation" / target / "0.metrics.json").read_text())
        (root / "metrics_by_step.json").write_text(json.dumps(metrics, indent=2) + "\n")

    for stage in ["math", "science"]:
        os.environ.update(TASK=stage, EXPERIMENT=f"tail-g{args.gamma}-{stage}")
        # Persist rank-0 TAIL_METRIC events as well as the complete stage log.
        with (root / f"{stage}.log").open("w") as log, (root / f"{stage}_tail_metrics.jsonl").open("w") as tail:
            with subprocess.Popen(commands[stage], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                    marker = "TAIL_METRIC "
                    if marker in line:
                        # Ray may prefix ANSI escapes/worker IDs; raw log is authoritative.
                        payload = line.split(marker, 1)[1]
                        try:
                            event, _ = json.JSONDecoder().raw_decode(payload)
                            tail.write(json.dumps(event) + "\n")
                            tail.flush()
                        except json.JSONDecodeError:
                            pass
                if process.wait() != 0:
                    raise subprocess.CalledProcessError(process.returncode, commands[stage])
        if stage == "math":
            model = root / "hf_models/01-math"
            merge(stage, 93, model)
            evaluate(model, "after_math")
        else:
            for step in SCIENCE_STEPS:
                model = root / "hf_models" / f"science_step_{step}"
                merge(stage, step, model)
                evaluate(model, f"science_step_{step}")
    print("COMPLETE " + str(root), flush=True)


if __name__ == "__main__":
    main()
