"""Run the A-group evaluator with the Slurm CPU allocation."""

from types import SimpleNamespace
import os
import json
from pathlib import Path
import subprocess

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
    async_key = "reward_model.launch_reward_fn_async="
    assert sum(arg.startswith(async_key) for arg in command) == 1, command
    command = [async_key + "True" if arg.startswith(async_key) else arg for arg in command]
    # Persist the command actually executed after CPU/GPU and async overrides.
    directory_key = "trainer.validation_data_dir="
    for arg in command:
        if arg.startswith(directory_key):
            invocation = Path(arg.split("=", 1)[1]) / "invocation.json"
            if invocation.is_file():
                invocation.write_text(json.dumps(command, indent=2) + "\n")
    return subprocess.run(command, **kwargs)


if __name__ == "__main__":
    # Rebind only this module's subprocess reference; preserve its scoring,
    # generation parameters, full test inputs and saved invocation artifacts.
    warmup_ab_evaluate.subprocess = SimpleNamespace(run=evaluator_run)
    warmup_ab_evaluate.main()
