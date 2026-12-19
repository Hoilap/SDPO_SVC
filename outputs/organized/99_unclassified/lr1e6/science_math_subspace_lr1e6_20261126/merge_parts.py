"""Collect the 16 disjoint parts of a measured checkpoint pair."""

import argparse
import json
from pathlib import Path

from measure import finalize


ROOT = Path(__file__).resolve().parent


def collect(job, parts_dir):
    arm = json.loads((ROOT / f"{job}-input.json").read_text())
    parts = [json.loads((parts_dir / f"{job}-part-{i}.json").read_text()) for i in range(16)]
    names = sorted(key for part in parts for key in part["matrices"])
    if len(names) != 252 or len(set(names)) != 252:
        raise ValueError("Expected 252 distinct projection matrices")
    for i, part in enumerate(parts):
        if sorted(part["matrices"]) != names[i::16]:
            raise ValueError(f"Unexpected matrix inventory in {job} part {i}")
        if any(part[key] != arm[key] for key in ("base", "target")):
            raise ValueError(f"Unexpected checkpoints in {job} part {i}")
    pooled = finalize(
        {**parts[0], "matrices": {k: v for part in parts for k, v in part["matrices"].items()}},
        arm,
    )
    (ROOT / f"{job}-result.json").write_text(json.dumps(pooled, indent=2) + "\n")


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("parts_dir", type=Path)
    command.add_argument("jobs", nargs="+")
    args = command.parse_args()
    for job in args.jobs:
        collect(job, args.parts_dir)
