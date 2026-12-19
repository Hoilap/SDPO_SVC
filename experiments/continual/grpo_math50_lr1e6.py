"""Math GRPO, LR=1e-6, 50 updates; inherit the reference chain and test only afterward."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_weights(model):
    if not (model / "config.json").is_file():
        raise FileNotFoundError(model / "config.json")
    index = model / "model.safetensors.index.json"
    names = (set(json.loads(index.read_text())["weight_map"].values()) if index.exists()
             else {p.name for p in model.glob("*.safetensors")})
    assert names, model
    for name in names:
        path = model / name
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            assert 0 < length < 100_000_000, path
            header = json.loads(stream.read(length))
        offsets = sorted(value["data_offsets"] for key, value in header.items() if key != "__metadata__")
        assert offsets and offsets[0][0] == 0, path
        assert all(a[1] == b[0] for a, b in zip(offsets, offsets[1:])), path
        assert offsets[-1][1] + 8 + length == path.stat().st_size, path


def prepare(reference, study_root):
    manifest = json.loads((reference / "study.json").read_text())
    original = Path(manifest["source"])
    target = study_root / "source"
    if target.exists() or (study_root / "source_snapshot.json").exists():
        raise FileExistsError("Study already prepared: " + str(study_root))
    study_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(original, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
    hashes = {str(p.relative_to(target)): digest(p)
              for top in ("verl", "data", "experiments")
              for p in sorted((target / top).rglob("*")) if p.is_file()}
    write_json(study_root / "source_snapshot.json", dict(
        copied_from=str(original), reference_jobs=[589465, 592879], source_sha256=hashes))
    shutil.copy2(reference / "study.json", study_root / "reference_study.json")
    print("SOURCE SNAPSHOT PREPARED: " + str(target), flush=True)


def build_command(reference, source, output):
    study = json.loads((reference / "study.json").read_text())
    parent = Path(study["parent_study"])
    baseline = json.loads((parent / "shared_math/math_train_command.json").read_text())
    if baseline[1:5] != ["-m", "experiments.continual.warmup_ab_train", "--config-name", "sdpo"]:
        raise ValueError("Unexpected reference Math entry point")
    original = dict(item.split("=", 1) for item in baseline[5:])
    expected = {
        "actor_rollout_ref.actor.optim.lr": "1e-5",
        "actor_rollout_ref.actor.optim.lr_warmup_steps": "0",
        "actor_rollout_ref.rollout.n": "4",
        "data.train_max_samples": "3000", "data.train_batch_size": "32",
        "data.shuffle": "False", "data.seed": "42",
        "data.max_prompt_length": "2048", "data.max_response_length": "2048",
        "trainer.total_training_steps": "93",
        "trainer.val_before_train": "False", "trainer.test_freq": "-1",
    }
    for key, value in expected.items():
        if original.get(key) != value:
            raise ValueError(f"Reference changed {key}: {original.get(key)}")
    changes = {
        "actor_rollout_ref.actor.optim.lr": "1e-6",
        "trainer.n_gpus_per_node": os.environ.get("SLURM_GPUS_ON_NODE", "4"),
        "actor_rollout_ref.actor.policy_loss.loss_mode": "vanilla",
        "trainer.total_training_steps": "50",
        "+trainer.warmup_checkpoint_steps": "[50]",
        "trainer.max_actor_ckpt_to_keep": "1",
        "trainer.group_name": "grpo-math50-lr1e6-ref589465-592879",
        "trainer.experiment_name": "grpo-math50-lr1e6-w0-seed42",
        "trainer.default_local_dir": str(output / "checkpoints/math"),
        "custom_reward_function.path": str(source / "verl/utils/reward_score/feedback/__init__.py"),
    }
    actual = original | changes
    assert all(actual[key] == value for key, value in original.items() if key not in changes)
    command = [sys.executable, *baseline[1:5], *(key + "=" + value for key, value in actual.items())]
    audit = dict(reference_jobs=[589465, 592879], reference_math_job=579948,
                 reference_study=str(reference), inherited_math_command=baseline,
                 changes={key: dict(before=original.get(key), after=value)
                          for key, value in changes.items()},
                 note="GRPO uses vanilla policy loss plus GRPO advantages. SDPO-specific teacher fields are inactive.")
    return command, Path(study["base_model"]), study, audit


def preflight(reference, source, study_root):
    import pyarrow.parquet as pq
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    validation_tree = ast.parse((source / "verl/trainer/ppo/validation_subset.py").read_text())
    validation_function = next(node for node in validation_tree.body
                               if isinstance(node, ast.FunctionDef) and node.name == "should_validate")
    namespace = {}
    exec(compile(ast.Module(body=[validation_function], type_ignores=[]), "validation_subset", "exec"), namespace)
    should_validate = namespace["should_validate"]

    output = study_root / "grpo"
    command, base, reference_study, audit = build_command(reference, source, output)
    with initialize_config_dir(version_base=None, config_dir=str(source / "verl/trainer/config")):
        config = compose(config_name="sdpo", overrides=command[5:])
    actor = config.actor_rollout_ref.actor
    assert actor.policy_loss.loss_mode == "vanilla"
    assert config.algorithm.adv_estimator == "grpo"
    assert config.algorithm.norm_adv_by_std_in_grpo is False
    assert not config.algorithm.use_kl_in_reward and not actor.use_kl_loss
    assert config.actor_rollout_ref.model.lora_rank == 0
    assert actor.strategy in ("fsdp", "fsdp2")
    assert actor.optim.lr == 1e-6 and actor.optim.lr_warmup_steps == 0
    assert actor.optim.lr_scheduler_type == "constant"
    assert actor.ppo_mini_batch_size == config.data.train_batch_size == 32
    assert config.actor_rollout_ref.rollout.n == 4
    assert config.data.max_response_length == config.actor_rollout_ref.rollout.response_length == 2048
    assert config.trainer.total_training_steps == 50
    assert config.trainer.warmup_checkpoint_steps == [50]
    assert config.trainer.val_before_train is False and config.trainer.test_freq == -1
    assert not any(should_validate(step, 50, -1) for step in range(51))
    assert config.trainer.resume_mode == "disable"
    assert Path(config.actor_rollout_ref.model.path) == base
    validate_weights(base)
    counts = {}
    for filename in set(config.data.train_files) | set(config.data.val_files):
        parquet = pq.ParquetFile(filename)
        assert {"prompt", "data_source", "reward_model"} <= set(parquet.schema_arrow.names), filename
        counts[filename] = parquet.metadata.num_rows
    assert sum(counts[name] for name in config.data.train_files) >= 3000
    assert sum(counts[name] for name in config.data.val_files) == 560
    inputs = set(config.data.train_files) | set(config.data.val_files)
    for filename in inputs:
        expected = reference_study["input_file_stats"][filename]
        stat = Path(filename).stat()
        assert stat.st_size == expected["size"] and stat.st_mtime_ns == expected["mtime_ns"], filename
    snapshot = json.loads((study_root / "source_snapshot.json").read_text())
    for relative, expected in snapshot["source_sha256"].items():
        assert digest(source / relative) == expected, relative
    evaluator = study_root / "a_group_four_stage_evaluate.py"
    if not evaluator.is_file():
        evaluator = source / "experiments/continual/a_group_four_stage_evaluate.py"
    assert evaluator.is_file()
    evaluation_source = source / "experiments/continual/warmup_ab_evaluate.py"
    evaluation_text = evaluation_source.read_text()
    evaluation_tree = ast.parse(evaluation_text)
    flags = {arg.value for node in ast.walk(evaluation_tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
             for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
    assert {"--model", "--name", "--val-files", "--output-root", "--agent-loop-workers", "--scorer"} <= flags
    assert "data.max_response_length=8192" in evaluation_text
    write_json(study_root / "audit/test_interface.json", dict(
        evaluator=str(evaluator), supported_flags=sorted(flags), questions=560,
        responses=4480, response_length=8192, parquet_rows=counts))
    write_json(study_root / "audit/train_command.json", command)
    write_json(study_root / "audit/reference_alignment.json", audit)
    (study_root / "audit/config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    write_json(study_root / "preflight_passed.json", dict(
        method="GRPO", full_parameter=True, steps=50, rollout_n=4, learning_rate=1e-6,
        train_response_length=2048, in_training_validation=False,
        final_test=dict(questions=560, responses_per_question=8, response_length=8192),
        data_file_stats="match_reference", source_sha256=snapshot["source_sha256"]))
    print("PREFLIGHT PASSED: full-parameter GRPO, 50 steps, n=4, response=2048, no training valid", flush=True)
    return command, base, config, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    reference, study_root = args.reference.resolve(), args.study_root.resolve()
    source, output = study_root / "source", study_root / "grpo"
    if args.prepare:
        if not args.preflight_only:
            parser.error("--prepare requires --preflight-only")
        prepare(reference, study_root)
    sys.path.insert(0, str(source))
    command, base, config, audit = preflight(reference, source, study_root)
    if args.preflight_only:
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Submit through Slurm")
    from omegaconf import OmegaConf

    output.mkdir(exist_ok=False)
    (output / "wandb").mkdir()
    os.environ.update(TASK="math", EXPERIMENT="grpo-math50-lr1e6-w0-seed42",
                      WANDB_MODE="offline", WANDB_DIR=str(output / "wandb"))
    write_json(output / "provenance.json", dict(
        job_id=os.environ["SLURM_JOB_ID"], base=str(base), alignment=audit, command=command,
        driver_sha256=digest(Path(__file__))))
    (output / "config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    print("START MATH GRPO: 50 updates; validation disabled", flush=True)
    subprocess.run(command, cwd=source, check=True)
    checkpoint = output / "checkpoints/math/global_step_50/actor"
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    model = output / "hf_models/01-math-raw"
    subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                    "--local_dir", str(checkpoint), "--target_dir", str(model)], cwd=source, check=True)
    validate_weights(model)
    write_json(output / "model_complete.json", dict(model=str(model), step=50))
    print("START POST-TRAINING FULL TEST: AIME24+AIME25+Math500, mean@8", flush=True)
    evaluator = study_root / "a_group_four_stage_evaluate.py"
    if not evaluator.is_file():
        evaluator = source / "experiments/continual/a_group_four_stage_evaluate.py"
    subprocess.run([sys.executable, str(evaluator),
                    "--model", str(model), "--name", "01-math",
                    "--val-files", *map(str, config.data.val_files),
                    "--output-root", str(output / "evaluation"),
                    "--agent-loop-workers", "2",
                    "--scorer", str(source / "verl/utils/reward_score/feedback/__init__.py")],
                   cwd=source, check=True)
    metrics = output / "evaluation/01-math/0.metrics.json"
    result = json.loads(metrics.read_text())
    assert result["num_questions"] == 560 and result["num_samples"] == 4480
    assert result["evaluation_kind"] == "test" and result["sampling_fraction"] == 1.0
    write_json(output / "complete.json", dict(job_id=os.environ["SLURM_JOB_ID"],
                                              model=str(model), steps=50, metrics=str(metrics)))
    print("COMPLETE MATH GRPO 50: " + str(metrics), flush=True)


if __name__ == "__main__":
    main()
