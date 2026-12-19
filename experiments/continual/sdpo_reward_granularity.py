"""Train one reward-granularity arm, merge checkpoints and measure delta spectra.

Run as a module from the repository root. --dry-run uses only the standard library.
"""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from experiments.continual.math_warmup_ab import digest, training_command


ARMS = {
    "dense_js": "direct",
    "sequence_js": "sequence_pg",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--stage", choices=["math", "science"], default="math")
    parser.add_argument("--initial-model", type=Path, required=True)
    parser.add_argument("--train-files", nargs="+", required=True)
    parser.add_argument("--val-files", nargs="+", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, nargs="+", default=[93])
    parser.add_argument("--device", default="cuda:0", help="Device for offline exact SVD")
    parser.add_argument("--group-reward-gate", action="store_true", help="Distill only nonconstant-reward groups")
    parser.add_argument("--group-reward-weighting", choices=["none", "abs_advantage"], default="none")
    parser.add_argument("--group-reward-epsilon", type=float, default=1e-6)
    parser.add_argument("--evaluate", action="store_true", help="Evaluate every saved checkpoint")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.group_reward_epsilon) or args.group_reward_epsilon <= 0:
        parser.error("group-reward-epsilon must be finite and positive")
    if not args.steps or min(args.steps) < 1 or not 0 <= args.warmup < max(args.steps):
        parser.error("steps must be positive; warmup must be below the final step")
    project = Path.cwd().resolve()
    model, root = args.initial_model.resolve(), args.output_root.resolve()
    mode = ARMS[args.arm]
    command = training_command(project, root, args.stage, model, args.train_files,
                               args.val_files, args.seed, args.warmup)
    changes = {
        "actor_rollout_ref.actor.self_distillation.group_reward_gate": str(args.group_reward_gate),
        "actor_rollout_ref.actor.self_distillation.group_reward_weighting": args.group_reward_weighting,
        "actor_rollout_ref.actor.self_distillation.group_reward_epsilon": str(args.group_reward_epsilon),
        "trainer.group_name": "sdpo-reward-granularity",
        "trainer.experiment_name": f"{args.arm}-{args.stage}-seed{args.seed}",
        "trainer.total_training_steps": str(max(args.steps)),
        "trainer.max_actor_ckpt_to_keep": str(len(set(args.steps))),
        "+trainer.warmup_checkpoint_steps": json.dumps(sorted(set(args.steps))),
        "actor_rollout_ref.actor.self_distillation.gradient_mode": mode,
        "actor_rollout_ref.actor.self_distillation.sequence_reward_reduction": "mean",
        "data.max_response_length": "2048",
        "actor_rollout_ref.rollout.response_length": "2048",
    }
    command = command[:5] + [item.split("=", 1)[0] + "=" +
        changes.pop(item.split("=", 1)[0], item.split("=", 1)[1]) for item in command[5:]]
    command.extend(key + "=" + value for key, value in changes.items())
    commands = [command]
    for step in sorted(set(args.steps)):
        target = root / "hf_models" / f"step_{step}"
        commands.extend([
            [sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
             "--local_dir", str(root / "checkpoints" / args.stage / f"global_step_{step}" / "actor"),
             "--target_dir", str(target)],
            [sys.executable, "-m", "experiments.continual.measure_delta_spectrum",
             "--base", str(model), "--trained", str(target), "--device", args.device,
             "--output", str(root / "spectra" / f"step_{step}.json")],
        ])
        if args.evaluate:
            commands.append([sys.executable, "experiments/continual/warmup_ab_evaluate.py",
                "--model", str(target), "--name", f"step_{step}", "--val-files", *args.val_files,
                "--output-root", str(root / "evaluation"), "--agent-loop-workers", "2",
                "--max-response-length", "2048"])
    print(json.dumps(dict(arm=args.arm, commands=commands), indent=2), flush=True)
    if args.dry_run:
        return
    # Compose the actual training configuration before allocating any model memory.
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from data.preflight_rl_dataset import validate_group
    from experiments.continual.math_warmup_ab import validate_model

    with initialize_config_dir(version_base=None, config_dir=str(project / "verl/trainer/config")):
        config = compose(config_name="sdpo", overrides=command[5:])
    if config.actor_rollout_ref.actor.strategy not in {"fsdp", "fsdp2"}:
        raise ValueError("Reward-granularity experiment requires the FSDP actor")
    assert config.data.max_response_length == config.actor_rollout_ref.rollout.response_length == 2048
    assert config.actor_rollout_ref.actor.self_distillation.full_logit_distillation
    assert config.actor_rollout_ref.actor.self_distillation.alpha == 0.5
    validate_model(model)
    validate_group("training", [Path(p) for p in args.train_files])
    validate_group("evaluation", [Path(p) for p in args.val_files])
    print("PREFLIGHT COMPLETE: " + json.dumps(dict(
        gradient_mode=config.actor_rollout_ref.actor.self_distillation.gradient_mode,
        response_length=config.actor_rollout_ref.rollout.response_length,
        checkpoint_steps=list(config.trainer.warmup_checkpoint_steps),
        max_checkpoints=config.trainer.max_actor_ckpt_to_keep,
        training_steps=config.trainer.total_training_steps)), flush=True)
    if args.preflight_only:
        return
    root.mkdir(parents=True, exist_ok=False)
    (root / "config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    sources = [Path(__file__), project / "verl/trainer/ppo/core_algos.py",
               project / "verl/workers/actor/dp_actor.py", project / "verl/workers/config/actor.py",
               project / "verl/trainer/ppo/sdpo_group.py", project / "verl/trainer/ppo/ray_trainer.py",
               project / "experiments/continual/measure_delta_spectrum.py"]
    manifest = dict(arm=args.arm, commands=commands, source_sha256={str(p): digest(p) for p in sources},
                    data_sha256={p: digest(p) for p in set(args.train_files + args.val_files)})
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    env = dict(os.environ, TASK=args.stage, EXPERIMENT=args.arm)
    for invocation in commands:
        subprocess.run(invocation, check=True, env=env)


if __name__ == "__main__":
    main()
