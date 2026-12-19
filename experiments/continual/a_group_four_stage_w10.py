"""Paired A-group four-stage study with ten warmup updates in every stage.

Reuse the previously audited frozen source and dataset selection. Train Math
once, then fork SDPO and SDPO-SVC from the exact same Math model.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from experiments.continual import a_group_four_stage_w0 as protocol
from a_group_four_stage_restart import evaluate, validate_weights


def command(source, root, stage, model, manifest):
    args = protocol.command(source, root, stage, model,
                            manifest["train"][stage], manifest["validation"][stage])
    replacements = {
        "actor_rollout_ref.actor.optim.lr_warmup_steps": "10",
        "trainer.group_name": "a-group-four-stage-w10",
        "+trainer.warmup_checkpoint_steps": "[93]",
        "trainer.max_actor_ckpt_to_keep": "1",
    }
    return [x.split("=", 1)[0] + "=" + replacements[x.split("=", 1)[0]]
            if x.split("=", 1)[0] in replacements else x for x in args]


def validate_inputs(manifest):
    source = Path(manifest["source"])
    assert protocol.source_hashes(source) == manifest["source_sha256"], "Frozen source changed"
    for name, expected in manifest["input_file_stats"].items():
        stat = Path(name).stat()
        assert dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) == expected, name
    validate_weights(Path(manifest["base_model"]))


def prepare(parent, study):
    assert (parent / "preflight_passed.json").is_file()
    manifest = json.loads((parent / "study.json").read_text())
    validate_inputs(manifest)
    assert manifest["warmup"] == dict.fromkeys(protocol.STAGES, 0)
    manifest.update(parent_study=str(parent), warmup=dict.fromkeys(protocol.STAGES, 10),
                    shared_math=True, retention="final checkpoint only; remove after verified HF export",
                    selection_provenance="Inherited audited selection; input file sizes and mtimes unchanged")
    manifest.pop("configurations", None)  # Regenerate from the actual w10 commands in preflight.
    study.mkdir(exist_ok=False)
    for name in ["a_group_four_stage_w10.py", "a_group_four_stage_restart.py"]:
        shutil.copy2(Path(__file__).with_name(name), study / name)
    manifest["driver_sha256"] = {name: protocol.digest(study / name) for name in [
        "a_group_four_stage_w10.py", "a_group_four_stage_restart.py"]}
    protocol.write_json(study / "study.json", manifest)
    probe = study / "write_probe.tmp"
    try:
        with probe.open("wb") as stream:
            for _ in range(64):
                stream.write(b"\0" * 1024 * 1024)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        probe.unlink(missing_ok=True)
    print("PREPARED: inherited dataset/source audit verified; storage write passed", flush=True)


def validate_drivers(study, manifest):
    for name, expected in manifest["driver_sha256"].items():
        assert protocol.digest(study / name) == expected, name


def preflight(study):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    manifest = json.loads((study / "study.json").read_text())
    assert not (study / "preflight_passed.json").exists()
    validate_inputs(manifest)
    validate_drivers(study, manifest)
    source = Path(manifest["source"])
    os.environ.update(TASK="configuration-audit", EXPERIMENT="a4-w10-preflight")
    configs = {}
    for stage in protocol.STAGES:
        cmd = command(source, study / "audit", stage, Path(manifest["base_model"]), manifest)
        with initialize_config_dir(version_base=None, config_dir=str(source / "verl/trainer/config")):
            c = OmegaConf.to_container(compose(config_name="sdpo", overrides=cmd[5:]), resolve=True)
        actor = c["actor_rollout_ref"]["actor"]
        assert actor["optim"]["lr_warmup_steps"] == 10
        assert actor["optim"]["lr"] == 1e-5 and actor["optim"]["lr_scheduler_type"] == "constant"
        assert actor["policy_loss"]["loss_mode"] == "sdpo"
        assert c["data"]["seed"] == 42 and c["data"]["max_response_length"] == 2048
        assert c["data"]["shuffle"] == (stage != "math")
        assert c["trainer"]["total_training_steps"] == 93
        assert c["trainer"]["warmup_checkpoint_steps"] == [93]
        assert c["ray_kwargs"]["ray_init"]["num_cpus"] == 16
        configs[stage] = c
        protocol.write_json(study / "audit" / (stage + "_train_command.json"), cmd)
        print("CONFIG VERIFIED " + stage + " warmup=10; inherited selection unchanged", flush=True)
    manifest["configurations"] = configs
    protocol.write_json(study / "study.json", manifest)
    protocol.write_json(study / "preflight_passed.json", dict(
        warmup=manifest["warmup"], source_sha256=manifest["source_sha256"],
        driver_sha256=manifest["driver_sha256"], inherited_data_audit="verified unchanged"))
    print("PREFLIGHT PASSED: all four stages warmup=10", flush=True)


def run(study, method):
    assert (study / "preflight_passed.json").is_file()
    manifest = json.loads((study / "study.json").read_text())
    validate_inputs(manifest)
    validate_drivers(study, manifest)
    assert int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) >= 16
    source = Path(manifest["source"])
    root = study / method
    root.mkdir(exist_ok=False)
    (root / "wandb").mkdir()
    os.environ.update(WANDB_MODE="offline", WANDB_DIR=str(root / "wandb"))
    current = Path(manifest["base_model"])
    stages = protocol.STAGES[:1] if method == "shared_math" else protocol.STAGES[1:]
    if method != "shared_math":
        assert (study / "shared_math/complete.json").is_file()
        current = study / "shared_math/hf_models/01-math-raw"
        validate_weights(current)
    protocol.write_json(root / "provenance.json", dict(job_id=os.environ["SLURM_JOB_ID"],
        method=method, shared_math=str(study / "shared_math/hf_models/01-math-raw"),
        warmup=manifest["warmup"], parent_study=manifest["parent_study"]))
    for stage in stages:
        os.environ.update(TASK=stage, EXPERIMENT="a4-w10-" + method + "-" + stage)
        cmd = command(source, root, stage, current, manifest)
        protocol.write_json(root / (stage + "_train_command.json"), cmd)
        print("START TRAIN " + method + " " + stage + " warmup=10", flush=True)
        subprocess.run(cmd, cwd=source, check=True)
        checkpoint = root / "checkpoints" / stage / "global_step_93"
        number = protocol.STAGES.index(stage) + 1
        raw = root / "hf_models" / f"{number:02d}-{stage}-raw"
        subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
            "--local_dir", str(checkpoint / "actor"), "--target_dir", str(raw)], cwd=source, check=True)
        validate_weights(raw)
        protocol.write_json(root / (stage + "_export_complete.json"), dict(model=str(raw)))
        shutil.rmtree(checkpoint)
        previous = current
        current = raw
        if method == "sdpo_svc":
            current = root / "hf_models" / f"{number:02d}-{stage}-svc"
            protocol.calibrate(Path(manifest["base_model"]), previous, raw, current, root, stage)
        metrics = evaluate(source, root, f"{number:02d}-{stage}", current, manifest, stage)
        protocol.write_json(root / (stage + "_complete.json"), dict(model=str(current), metrics=metrics, step=93))
        print("BOUNDARY COMPLETE " + method + " " + stage, flush=True)
    protocol.write_json(root / "complete.json", dict(job_id=os.environ["SLURM_JOB_ID"], model=str(current)))
    print("COMPLETE " + method, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--parent-study", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--run", choices=["shared_math", "sdpo", "sdpo_svc"])
    args = parser.parse_args()
    if args.prepare:
        assert args.parent_study
        prepare(args.parent_study.resolve(), args.study_root.resolve())
    elif args.preflight:
        preflight(args.study_root.resolve())
    else:
        run(args.study_root.resolve(), args.run)
