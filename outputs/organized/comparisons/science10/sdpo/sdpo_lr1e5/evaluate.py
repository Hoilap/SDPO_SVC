"""Run the A-group evaluator with the Slurm CPU allocation."""

from types import SimpleNamespace
import os
import subprocess
import json
from pathlib import Path

from experiments.continual import warmup_ab_evaluate


def evaluator_run(command, **kwargs):
    cpu_key = "ray_kwargs.ray_init.num_cpus="
    assert sum(arg.startswith(cpu_key) for arg in command) == 1, command
    cpu_count = int(os.environ.get("SLURM_CPUS_PER_TASK", "24"))
    if cpu_count < 1:
        raise ValueError("SLURM_CPUS_PER_TASK must be positive")
    command = [cpu_key + str(cpu_count) if arg.startswith(cpu_key) else arg for arg in command]
    gpu_count = int(os.environ.get("SLURM_GPUS_ON_NODE", "4"))
    if gpu_count < 2 or gpu_count % 2:
        raise ValueError("Evaluation requires an even GPU count of at least 2 (tensor parallelism=2)")
    gpu_key = "trainer.n_gpus_per_node="
    assert sum(arg.startswith(gpu_key) for arg in command) == 1, command
    command = [gpu_key + str(gpu_count) if arg.startswith(gpu_key) else arg for arg in command]
    worker_key = "++trainer.validation_reward_num_workers="
    assert sum(arg.startswith(worker_key) for arg in command) == 1, command
    command = [worker_key + "4" if arg.startswith(worker_key) else arg for arg in command]
    output = next(arg.split("=", 1)[1] for arg in command if arg.startswith("trainer.validation_data_dir="))
    (Path(output) / "invocation.json").write_text(json.dumps(command, indent=2) + "\n")
    return subprocess.run(command, **kwargs)


if __name__ == "__main__":
    # Rebind only this module's subprocess reference; preserve its scoring,
    # generation parameters, full test inputs and saved invocation artifacts.
    warmup_ab_evaluate.subprocess = SimpleNamespace(run=evaluator_run)
    warmup_ab_evaluate.main()
