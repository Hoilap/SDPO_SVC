"""Science step-50 boundary ablation, followed by paired Tool/Code training."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from experiments.continual import a_group_four_stage_w0 as protocol
from a_group_four_stage_restart import evaluate, validate_weights


STEPS = {"science": 50, "tool": 93, "code": 93}


def command(source, root, stage, model, manifest):
    args = protocol.command(source, root, stage, model,
                            manifest["train"][stage], manifest["validation"][stage])
    replacements = {
        "trainer.group_name": "a-group-science50-w0",
        "trainer.total_training_steps": str(STEPS[stage]),
        "+trainer.warmup_checkpoint_steps": json.dumps([STEPS[stage]]),
        "trainer.max_actor_ckpt_to_keep": "1",
    }
    return [x.split("=", 1)[0] + "=" + replacements[x.split("=", 1)[0]]
            if x.split("=", 1)[0] in replacements else x for x in args]


def validate_inputs(manifest):
    assert protocol.source_hashes(Path(manifest["source"])) == manifest["source_sha256"]
    for name, expected in manifest["input_file_stats"].items():
        stat = Path(name).stat()
        assert dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) == expected, name
    for model in [manifest["base_model"], manifest["shared_math_model"]]:
        validate_weights(Path(model))


def validate_drivers(study, manifest):
    for name, expected in manifest["driver_sha256"].items():
        assert protocol.digest(study / name) == expected, name


def prepare(parent, study):
    assert (parent / "preflight_passed.json").is_file()
    assert (parent / "shared_math/complete.json").is_file()
    manifest = json.loads((parent / "study.json").read_text())
    assert manifest["warmup"] == dict.fromkeys(protocol.STAGES, 0)
    manifest.update(parent_study=str(parent), shared_math_model=str(
        parent / "shared_math/hf_models/01-math-raw"), stage_steps=STEPS,
        shared_science=True, math_retrained=False,
        retention="Final checkpoint only; remove after verified HF export",
        selection_provenance="Inherited audit; source hash and input file stats verified unchanged")
    manifest.pop("configurations", None)
    validate_inputs(manifest)
    study.mkdir(exist_ok=False)
    names = ["a_group_science50.py", "a_group_four_stage_restart.py"]
    for name in names:
        shutil.copy2(Path(__file__).with_name(name), study / name)
    manifest["driver_sha256"] = {name: protocol.digest(study / name) for name in names}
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
    print("PREPARED: original Math, inputs, source and storage verified", flush=True)


def preflight(study):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    manifest = json.loads((study / "study.json").read_text())
    assert not (study / "preflight_passed.json").exists()
    validate_inputs(manifest)
    validate_drivers(study, manifest)
    source = Path(manifest["source"])
    os.environ.update(TASK="configuration-audit", EXPERIMENT="a4-science50-preflight")
    configs = {}
    for stage, steps in STEPS.items():
        cmd = command(source, study / "audit", stage, Path(manifest["shared_math_model"]), manifest)
        with initialize_config_dir(version_base=None, config_dir=str(source / "verl/trainer/config")):
            c = OmegaConf.to_container(compose(config_name="sdpo", overrides=cmd[5:]), resolve=True)
        actor = c["actor_rollout_ref"]["actor"]
        assert actor["optim"]["lr_warmup_steps"] == 0
        assert actor["optim"]["lr"] == 1e-5 and actor["optim"]["lr_scheduler_type"] == "constant"
        assert actor["policy_loss"]["loss_mode"] == "sdpo"
        assert c["data"]["seed"] == 42 and c["data"]["max_response_length"] == 2048
        assert c["data"]["shuffle"] is True
        assert c["trainer"]["total_training_steps"] == steps
        assert c["trainer"]["warmup_checkpoint_steps"] == [steps]
        assert c["ray_kwargs"]["ray_init"]["num_cpus"] == 16
        configs[stage] = c
        protocol.write_json(study / "audit" / (stage + "_train_command.json"), cmd)
        print(f"CONFIG VERIFIED {stage} steps={steps} warmup=0", flush=True)
    manifest["configurations"] = configs
    protocol.write_json(study / "study.json", manifest)
    protocol.write_json(study / "preflight_passed.json", dict(
        warmup=manifest["warmup"], stage_steps=STEPS, source_sha256=manifest["source_sha256"],
        driver_sha256=manifest["driver_sha256"], shared_math_model=manifest["shared_math_model"]))
    print("PREFLIGHT PASSED: Science50 / Tool93 / Code93, warmup=0", flush=True)


def train_export(source, root, stage, current, manifest):
    steps = STEPS[stage]
    os.environ.update(TASK=stage, EXPERIMENT="a4-science50-" + root.name + "-" + stage)
    cmd = command(source, root, stage, current, manifest)
    protocol.write_json(root / (stage + "_train_command.json"), cmd)
    print(f"START TRAIN {root.name} {stage} steps={steps} warmup=0", flush=True)
    subprocess.run(cmd, cwd=source, check=True)
    checkpoint = root / "checkpoints" / stage / f"global_step_{steps}"
    number = protocol.STAGES.index(stage) + 1
    raw = root / "hf_models" / f"{number:02d}-{stage}-raw"
    subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
        "--local_dir", str(checkpoint / "actor"), "--target_dir", str(raw)], cwd=source, check=True)
    validate_weights(raw)
    protocol.write_json(root / (stage + "_export_complete.json"), dict(model=str(raw), step=steps))
    shutil.rmtree(checkpoint)
    return raw


def boundary(source, root, stage, current, manifest):
    number = protocol.STAGES.index(stage) + 1
    metrics = evaluate(source, root, f"{number:02d}-{stage}", current, manifest, stage)
    protocol.write_json(root / (stage + "_complete.json"), dict(
        model=str(current), metrics=metrics, step=STEPS[stage]))
    print("BOUNDARY COMPLETE " + root.name + " " + stage, flush=True)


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
    current = Path(manifest["shared_math_model"])
    protocol.write_json(root / "provenance.json", dict(job_id=os.environ["SLURM_JOB_ID"],
        method=method, shared_math=str(current), shared_science=str(
            study / "shared_science/hf_models/02-science-raw"), stage_steps=STEPS,
        warmup=manifest["warmup"], parent_study=manifest["parent_study"]))
    if method == "shared_science":
        current = train_export(source, root, "science", current, manifest)
        boundary(source, root, "science", current, manifest)
    else:
        assert (study / "shared_science/complete.json").is_file()
        current = study / "shared_science/hf_models/02-science-raw"
        validate_weights(current)
        if method == "sdpo_svc":
            calibrated = root / "hf_models/02-science-svc"
            protocol.calibrate(Path(manifest["base_model"]), Path(manifest["shared_math_model"]),
                               current, calibrated, root, "science")
            current = calibrated
            boundary(source, root, "science", current, manifest)
        else:
            marker = json.loads((study / "shared_science/science_complete.json").read_text())
            protocol.write_json(root / "science_complete.json", marker)
        for stage in ["tool", "code"]:
            previous = current
            current = train_export(source, root, stage, previous, manifest)
            if method == "sdpo_svc":
                raw = current
                current = root / "hf_models" / f"{protocol.STAGES.index(stage)+1:02d}-{stage}-svc"
                protocol.calibrate(Path(manifest["base_model"]), previous, raw, current, root, stage)
            boundary(source, root, stage, current, manifest)
    protocol.write_json(root / "complete.json", dict(job_id=os.environ["SLURM_JOB_ID"], model=str(current)))
    print("COMPLETE " + method, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--parent-study", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--run", choices=["shared_science", "sdpo", "sdpo_svc"])
    args = parser.parse_args()
    if args.prepare:
        assert args.parent_study
        prepare(args.parent_study.resolve(), args.study_root.resolve())
    elif args.preflight:
        preflight(args.study_root.resolve())
    else:
        run(args.study_root.resolve(), args.run)
