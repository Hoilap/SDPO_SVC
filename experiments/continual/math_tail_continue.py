"""Continue a finished Math-tail run with evaluation and original Science SDPO."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from experiments.continual.math_warmup_ab import digest, validate_model
from experiments.continual.math_tail_update import SCIENCE_STEPS, replace


def prepare(project, reference, root):
    previous = json.loads((reference / "provenance.json").read_text())
    model = reference / "hf_models/01-math"
    validate_model(model)
    events = [json.loads(line) for line in (reference / "math_tail_metrics.jsonl").read_text().splitlines()]
    assert any(e.get("kind") == "step" and e["step"] == 93 for e in events), reference
    assert not (reference / "checkpoints/science").exists(), "Science already exists in reference run"
    # Preserve all original Science hyperparameters/data; rewrite paths only.
    before = previous["commands"]["science"]
    command = replace(before, {
        "actor_rollout_ref.model.path": str(model),
        "actor_rollout_ref.actor.self_distillation.teacher_path": str(model),
        "trainer.default_local_dir": str(root / "checkpoints/science"),
        "custom_reward_function.path": str(project / "verl/utils/reward_score/feedback/__init__.py"),
    })
    values = dict(item.split("=", 1) for item in command[5:])
    assert values.get("actor_rollout_ref.actor.optim.optimizer", "AdamW") == "AdamW"
    assert values["actor_rollout_ref.actor.optim.lr"] == "1e-5"
    assert values["actor_rollout_ref.actor.optim.lr_warmup_steps"] == "10"
    assert values["trainer.total_training_steps"] == "93"
    assert values["actor_rollout_ref.model.path"] == values["actor_rollout_ref.actor.self_distillation.teacher_path"]
    validation = json.loads(values["data.val_files"])
    assert len(validation) == 8
    return previous, model, command, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    project, reference = Path.cwd().resolve(), args.reference_root.resolve()
    job = os.environ.get("SLURM_JOB_ID", "preview")
    root = args.output_root.resolve() / f"gamma{json.loads((reference / 'provenance.json').read_text())['gamma']}" / job
    previous, math_model, command, validation = prepare(project, reference, root)
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from data.preflight_rl_dataset import validate_group

    os.environ.update(TASK="science", EXPERIMENT="math-tail-continue")
    with initialize_config_dir(version_base=None, config_dir=str(project / "verl/trainer/config")):
        config = compose(config_name="sdpo", overrides=command[5:])
    a = config.actor_rollout_ref.actor
    assert a.optim.optimizer == "AdamW" and a.optim.optimizer_impl == "torch.optim"
    assert a.optim.override_optimizer_config is None
    assert config.trainer.warmup_checkpoint_steps == SCIENCE_STEPS
    validate_group("Science training", [Path(p) for p in config.data.train_files])
    validate_group("complete evaluation", [Path(p) for p in validation])
    # Validate actual dataset bytes against the parent run before continuing.
    for path in list(config.data.train_files) + validation:
        assert digest(path) == previous["data_sha256"][path], path
    # Only the evaluation helper and continuation launcher may differ from the
    # saved Math run. Preserve the training, dataset, scoring and config sources.
    allowed = {"experiments/continual/warmup_ab_evaluate.py"}
    for name, expected in previous["source_sha256"].items():
        if name not in allowed:
            assert digest(project / name) == expected, name
    print("CONTINUATION PREFLIGHT PASSED " + json.dumps(dict(reference=str(reference),
        math_model=str(math_model), gamma=previous["gamma"], science_command=command)), flush=True)
    if args.preflight_only:
        return
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("Submit through Slurm")
    root.mkdir(parents=True, exist_ok=False)
    (root / "wandb").mkdir()
    os.environ.update(WANDB_MODE="offline", WANDB_DIR=str(root / "wandb"))
    provenance = dict(reference_root=str(reference), parent_job_id=previous["job_id"],
        gamma=previous["gamma"], job_id=job, math_model=str(math_model), math_retrained=False,
        command=command, configuration=OmegaConf.to_container(config, resolve=True),
        source_sha256={str(p.relative_to(project)): digest(p) for p in [Path(__file__).resolve(),
            project / "experiments/continual/warmup_ab_evaluate.py"]})
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    metrics = {}

    def evaluate(model, name):
        metrics[name] = {}
        groups = [("aime24", validation[:1]), ("aime25", validation[1:2]),
                  ("math500_science", validation[2:])]
        for benchmark, files in groups:
            target = f"{name}/{benchmark}"
            subprocess.run([sys.executable, "experiments/continual/warmup_ab_evaluate.py",
                "--model", str(model), "--name", target, "--output-root", str(root / "evaluation"),
                "--agent-loop-workers", "2", "--val-files", *files], check=True)
            metrics[name][benchmark] = json.loads((root / "evaluation" / target / "0.metrics.json").read_text())
            # Persist every successful benchmark rather than losing partial results.
            (root / "metrics_by_step.json").write_text(json.dumps(metrics, indent=2) + "\n")

    evaluate(math_model, "after_math")
    os.environ.update(TASK="science", EXPERIMENT=f"tail-g{previous['gamma']}-science")
    with (root / "science.log").open("w") as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait() != 0:
                raise subprocess.CalledProcessError(process.returncode, command)
    for step in SCIENCE_STEPS:
        actor = root / "checkpoints/science" / f"global_step_{step}/actor"
        target = root / "hf_models" / f"science_step_{step}"
        subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                        "--local_dir", str(actor), "--target_dir", str(target)], check=True)
        validate_model(target)
        evaluate(target, f"science_step_{step}")
    print("COMPLETE CONTINUATION " + str(root), flush=True)


if __name__ == "__main__":
    main()
