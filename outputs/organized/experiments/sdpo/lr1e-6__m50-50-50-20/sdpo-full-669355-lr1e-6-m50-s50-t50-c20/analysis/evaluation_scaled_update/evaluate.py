"""Replay the original 669355 Math50 evaluation on a scaled update."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent / "sdpo_full/study-20261117-lr1e6-m50-s50-t50-c20"
ORIGINAL = STUDY / "sdpo/evaluation/01-math"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=10.0)
    args = parser.parse_args()
    scale = args.scale
    if not math.isfinite(scale) or scale <= 0:
        parser.error("--scale must be finite and positive")
    tag = str(scale).removesuffix(".0").replace(".", "p")
    model = ROOT / f"669355-50-delta{tag}x"
    output = ROOT / f"evaluation-delta{tag}x"
    provenance = json.loads((model / "extrapolation.json").read_text())
    if provenance["scale"] != scale or provenance["step"] != 50:
        raise ValueError("Unexpected extrapolated model")
    metrics = output / "0.metrics.json"
    if metrics.exists():
        raise FileExistsError(metrics)
    output.mkdir(exist_ok=True)
    original = json.loads((ORIGINAL / "invocation.json").read_text())
    replacements = {
        "actor_rollout_ref.model.path": model,
        "trainer.validation_data_dir": output,
        "trainer.default_local_dir": output / "runtime",
    }
    allocated_gpus = os.environ.get("SLURM_GPUS_ON_NODE")
    if allocated_gpus is not None:
        replacements["trainer.n_gpus_per_node"] = int(allocated_gpus)
    allocated_cpus = os.environ.get("SLURM_CPUS_ON_NODE")
    if allocated_cpus is not None:
        num_cpus = int(allocated_cpus)
        replacements["ray_kwargs.ray_init.num_cpus"] = num_cpus
        if allocated_gpus == "2" and num_cpus <= 16:
            replacements["++trainer.validation_reward_num_workers"] = 2
    command = []
    for argument in original:
        key = argument.split("=", 1)[0]
        command.append(f"{key}={replacements[key]}" if key in replacements else argument)
    if sum(argument.split("=", 1)[0] in replacements for argument in original) != len(replacements):
        raise ValueError("The historical command did not contain the expected overrides")
    (output / "invocation.json").write_text(json.dumps(command, indent=2) + "\n")
    env = dict(os.environ, TASK="math", EXPERIMENT=f"math50-sdpo-delta{tag}x",
               PYTHONPATH=str(STUDY / "source"))
    subprocess.run(command, cwd=STUDY / "source", env=env, check=True)
    result = json.loads(metrics.read_text())
    expected = json.loads((ORIGINAL / "0.metrics.json").read_text())
    if result["num_samples"] != expected["num_samples"] or result["num_samples"] != 4480:
        raise ValueError("Unexpected number of Math50 evaluation samples")
    result.update({key: expected[key] for key in (
        "evaluation_kind", "sampling_fraction", "num_questions", "responses_per_question", "questions_by_source",
    )})
    temporary = metrics.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(metrics)
    print(f"MATH50 {scale:g}X FULL EVALUATION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
