"""Restart the zero-warmup study from its completed, shared Science boundary.

Use the original frozen source through PYTHONPATH. Only checkpoint retention
changes; incomplete stages restart with their original stage initialization.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

from experiments.continual import a_group_four_stage_w0 as protocol


def validate_weights(model):
    protocol.validate_model(model)
    index = model / "model.safetensors.index.json"
    names = (set(json.loads(index.read_text())["weight_map"].values()) if index.exists()
             else {p.name for p in model.glob("*.safetensors")})
    for name in names:
        path = model / name
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            assert 0 < length < 100_000_000, path
            header = json.loads(stream.read(length))
        offsets = sorted(v["data_offsets"] for k, v in header.items() if k != "__metadata__")
        assert offsets and offsets[0][0] == 0, path
        assert all(a[1] == b[0] for a, b in zip(offsets, offsets[1:])), path
        assert offsets[-1][1] + 8 + length == path.stat().st_size, path


def preflight(study, restart):
    source = study / "source"
    manifest = json.loads((study / "study.json").read_text())
    assert (study / "preflight_passed.json").is_file()
    assert protocol.source_hashes(source) == manifest["source_sha256"]
    for name, expected in manifest["input_file_stats"].items():
        stat = Path(name).stat()
        assert dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) == expected, name
    for arm, stage in [("shared_math", "math"), ("sdpo", "science")]:
        marker = json.loads((study / arm / (stage + "_complete.json")).read_text())
        validate_weights(Path(marker["model"]))
    left = json.loads((study / "sdpo/science_train_command.json").read_text())
    right = json.loads((study / "sdpo_svc/science_train_command.json").read_text())
    ignored = ("trainer.experiment_name=", "trainer.default_local_dir=")
    assert [x for x in left if not x.startswith(ignored)] == [
        x for x in right if not x.startswith(ignored)]
    restart.mkdir(exist_ok=True)
    probe = restart / "storage_probe.tmp"
    try:
        with probe.open("wb") as stream:
            for _ in range(64):
                stream.write(b"\0" * (1024 * 1024))
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        probe.unlink(missing_ok=True)
    protocol.write_json(restart / "preflight_passed.json", dict(
        source_sha256=manifest["source_sha256"], shared_science=True,
        settings="Original A-group, warmup=0, 93 steps; save final checkpoint only",
        driver_sha256=protocol.digest(Path(__file__))))
    print("RESTART PREFLIGHT PASSED: source, inputs, shared models, commands, storage", flush=True)


def evaluate(source, root, name, model, manifest, stage):
    subprocess.run([sys.executable, str(source / "experiments/continual/a_group_four_stage_evaluate.py"),
        "--model", str(model), "--name", name, "--output-root", str(root / "evaluation"),
        "--agent-loop-workers", "2", "--dump-generations", "--scorer",
        str(source / "verl/utils/reward_score/feedback/__init__.py"), "--val-files",
        *manifest["validation"][stage]], cwd=source, check=True)
    directory = root / "evaluation" / name
    protocol.archive_generations(directory)
    subprocess.run([sys.executable, str(source / "experiments/continual/warmup_reference_nll.py"),
        "--model", str(model), "--output", str(directory / "reference_nll.json"),
        "--val-files", *manifest["validation"]["math"]], cwd=source, check=True)
    return str(directory / "0.metrics.json")


def run(study, restart, method):
    preflight(study, restart)
    assert int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) >= protocol.RAY_CPUS
    source = study / "source"
    manifest = json.loads((study / "study.json").read_text())
    root = restart / method
    root.mkdir(exist_ok=False)
    (root / "wandb").mkdir()
    os.environ.update(WANDB_MODE="offline", WANDB_DIR=str(root / "wandb"))
    current = study / "sdpo/hf_models/02-science-raw"
    protocol.write_json(root / "provenance.json", dict(job_id=os.environ["SLURM_JOB_ID"],
        original_study=str(study), shared_science=str(current), method=method,
        retention="final checkpoint only, removed after successful HF export"))
    if method == "sdpo_svc":
        calibrated = root / "hf_models/02-science-svc"
        protocol.calibrate(Path(manifest["base_model"]),
            study / "shared_math/hf_models/01-math-raw", current, calibrated, root, "science")
        current = calibrated
        metrics = evaluate(source, root, "02-science", current, manifest, "science")
    else:
        metrics = str(study / "sdpo/evaluation/02-science/0.metrics.json")
    protocol.write_json(root / "science_complete.json", dict(model=str(current), metrics=metrics, step=93))
    for stage in ["tool", "code"]:
        os.environ.update(TASK=stage, EXPERIMENT="a4-w0-restart-" + method + "-" + stage)
        command = protocol.command(source, root, stage, current,
                                   manifest["train"][stage], manifest["validation"][stage])
        changes = {"+trainer.warmup_checkpoint_steps": "[93]", "trainer.max_actor_ckpt_to_keep": "1"}
        command = [x.split("=", 1)[0] + "=" + changes[x.split("=", 1)[0]]
                   if x.split("=", 1)[0] in changes else x for x in command]
        protocol.write_json(root / (stage + "_train_command.json"), command)
        print("START TRAIN " + method + " " + stage + " warmup=0 fresh-stage", flush=True)
        subprocess.run(command, cwd=source, check=True)
        checkpoint = root / "checkpoints" / stage / "global_step_93"
        number = protocol.STAGES.index(stage) + 1
        raw = root / "hf_models" / f"{number:02d}-{stage}-raw"
        subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
            "--local_dir", str(checkpoint / "actor"), "--target_dir", str(raw)], cwd=source, check=True)
        validate_weights(raw)
        protocol.write_json(root / (stage + "_export_complete.json"), dict(model=str(raw), checkpoint=str(checkpoint)))
        # The completed HF export retains the weights; these checkpoints contain no optimizer.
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
    parser.add_argument("--restart-root", type=Path, required=True)
    parser.add_argument("--run", choices=["sdpo", "sdpo_svc"])
    args = parser.parse_args()
    if args.run:
        run(args.study_root.resolve(), args.restart_root.resolve(), args.run)
    else:
        preflight(args.study_root.resolve(), args.restart_root.resolve())
