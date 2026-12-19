"""Measure stage-local weight-update spectra without modifying checkpoints."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.root / "manifest.json").read_text())
    task = manifest["tasks"][args.task]
    target = args.root / "spectra" / (task["key"] + ".json")
    print("STAGE_ANALYSIS " + json.dumps(task), flush=True)
    if target.exists():
        raise FileExistsError(target)
    subprocess.run([
        sys.executable, "-m", "experiments.continual.measure_delta_spectrum",
        "--base", task["base"], "--trained", task["trained"],
        "--device", "cuda:0", "--output", str(target),
    ], check=True)
    data = json.loads(target.read_text())
    assert len(data["matrices"]) == 252
    assert data["method"] == "exact_fp32_svdvals"
    assert data["base"] == str(Path(task["base"]).resolve())
    assert data["trained"] == str(Path(task["trained"]).resolve())
    result = dict(task=task, job_id=os.environ["SLURM_JOB_ID"],
                  array_job_id=os.environ["SLURM_ARRAY_JOB_ID"],
                  spectrum=str(target), aggregate=data["aggregate"])
    (args.root / (task["key"] + "_complete.json")).write_text(
        json.dumps(result, indent=2) + "\n")
    print("COMPLETE " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
