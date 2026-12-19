"""Isolated SDPO entry point that saves selected steps inside the Ray actor."""

from pathlib import Path

import hydra
import ray

from verl.trainer.main_ppo import TaskRunner, run_ppo
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils.device import auto_set_device


class ProbeTaskRunner(TaskRunner):
    def run(self, config):
        selected = set(config.trainer.warmup_checkpoint_steps)
        original = RayPPOTrainer._save_checkpoint

        def save_selected(trainer):
            if trainer.global_steps in selected:
                return original(trainer)

        # This actor hosts one trainer. Patch locally, never the generic runner
        # used by other experiments, and restore even if training fails.
        RayPPOTrainer._save_checkpoint = save_selected
        print(f"WARMUP PROBE CHECKPOINT STEPS: {sorted(selected)}", flush=True)
        try:
            return super().run(config)
        finally:
            RayPPOTrainer._save_checkpoint = original


@hydra.main(config_path=str(Path(__file__).resolve().parents[2] / "verl/trainer/config"),
            config_name="sdpo", version_base=None)
def main(config):
    auto_set_device(config)
    run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(ProbeTaskRunner))


if __name__ == "__main__":
    main()
