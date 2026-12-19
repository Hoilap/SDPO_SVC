"""CPU-only checks for the continual runner's opt-in smoke profile."""

import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "experiments/continual/run_sdpo_svc_cl.sh"
SMOKE_RUNNER = ROOT / "experiments/continual/smoke.sh"
TRY_RUNNER = ROOT / "experiments/continual/try.sh"
FULL_RUNNER = ROOT / "experiments/continual/full.sh"
GRPO_TRY_RUNNER = ROOT / "experiments/continual/grpo_try.sh"


class SmokeProfileTest(unittest.TestCase):
    def commands(self, module="verl.trainer.main_ppo", runner=RUNNER, **overrides):
        with tempfile.TemporaryDirectory(prefix="sdpo-profile-test-") as output:
            # These tests inspect generated commands only; they must not require
            # the cluster's Conda installation or activate a real environment.
            conda_root = Path(output) / "conda"
            init = conda_root / "etc/profile.d/conda.sh"
            init.parent.mkdir(parents=True)
            init.write_text("conda() { return 0; }\n")
            env = {key: os.environ[key] for key in ("PATH", "HOME") if key in os.environ}
            env.update(OUTPUT_ROOT=output, SDPO_CONDA_ROOT=str(conda_root), **overrides)
            result = subprocess.run(
                ["bash", str(runner), "--dry-run"],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
            return [
                shlex.split(line.removeprefix("DRY-RUN: "))
                for line in result.stdout.splitlines()
                if line.startswith(f"DRY-RUN: python3 -m {module} ")
            ]

    def test_plain_sdpo_try_has_same_cap_and_no_svc(self):
        runner = ROOT / "experiments/continual/sdpo_try.sh"
        commands = self.commands(runner=runner)
        self.assertEqual(len(commands), 4)
        for command in commands:
            for value in ("sdpo", "data.train_max_samples=3000", "data.shuffle=false",
                          "trainer.total_epochs=1", "data.train_batch_size=32",
                          "actor_rollout_ref.rollout.n=4",
                          "reward_model.launch_reward_fn_async=true",
                          "actor_rollout_ref.actor.self_distillation.alpha=0.5"):
                self.assertIn(value, command)
            self.assertTrue(any("trainer.experiment_name=SDPO-CL-" in x for x in command))
        self.assertEqual(self.commands(module="verl.model_merger.svc", runner=runner), [])

    def test_stage_test_is_separate_and_uses_boundary_model(self):
        runner = ROOT / "experiments/continual/sdpo_try.sh"
        # Inspect script separately: test uses the cumulative VAL_FILES and
        # exported boundary model, while training keeps the fixed 10% subset.
        source = RUNNER.read_text()
        self.assertIn('--model "$CURRENT_MODEL"', source)
        self.assertIn('--output-root "$EVAL_RESULT_ROOT/test"', source)
        for command in self.commands(runner=runner):
            self.assertIn("data.training_val_fraction=0.1", command)
            self.assertIn("data.training_val_seed=42", command)
            self.assertIn("actor_rollout_ref.rollout.val_kwargs.n=8", command)

    def test_four_gpu_svc_overrides_single_device(self):
        devices = "cuda:0,cuda:1,cuda:2,cuda:3"
        commands = self.commands(module="verl.model_merger.svc", RUN_PROFILE="smoke", SVC_DEVICES=devices)
        self.assertEqual(len(commands), 4)
        for command in commands:
            self.assertEqual(command[command.index("--devices") + 1], devices)
            self.assertNotIn("--device", command)
        for command in self.commands(module="verl.model_merger.svc"):
            self.assertEqual(command[command.index("--device") + 1], "cpu")
            self.assertNotIn("--devices", command)

    def test_smoke_all_four_tasks(self):
        commands = self.commands(RUN_PROFILE="smoke")
        self.assertEqual(len(commands), 4)
        self.assertIn("#SBATCH --cpus-per-task=24", RUNNER.read_text())
        for command in commands:
            self.assertIn("ray_kwargs.ray_init.num_cpus=24", command)
            self.assertIn("reward_model.launch_reward_fn_async=true", command)
            self.assertIn("reward_model.async_reward_num_workers=2", command)
            for value in (
                "sdpo_smoke",
                "data.train_batch_size=8",
                "data.train_max_samples=128",
                "trainer.total_training_steps=2",
                "actor_rollout_ref.rollout.n=4",
                "actor_rollout_ref.actor.ppo_mini_batch_size=8",
                "actor_rollout_ref.actor.optim.lr_warmup_steps=0",
                "actor_rollout_ref.rollout.val_kwargs.n=1",
            ):
                self.assertIn(value, command)

    def test_ray_cpu_count_is_independently_overridable(self):
        commands = self.commands(RUN_PROFILE="smoke", RAY_NUM_CPUS="16")
        for command in commands:
            self.assertIn("ray_kwargs.ray_init.num_cpus=16", command)

    def test_ray_cpu_count_rejects_infeasible_placement_group(self):
        with self.assertRaises(subprocess.CalledProcessError) as raised:
            self.commands(RUN_PROFILE="smoke", RAY_NUM_CPUS="12")
        self.assertIn("need at least 15", raised.exception.stderr)

    def test_async_reward_rejects_no_free_ray_cpu(self):
        with self.assertRaises(subprocess.CalledProcessError) as raised:
            self.commands(RAY_NUM_CPUS="13")
        self.assertIn("need at least 15", raised.exception.stderr)

    def test_synchronous_reward_allows_training_only_ray_cpu_budget(self):
        for command in self.commands(ASYNC_REWARD="false", RAY_NUM_CPUS="13"):
            self.assertIn("reward_model.launch_reward_fn_async=false", command)

    def test_ray_cpu_count_follows_cpu_allocation(self):
        for command in self.commands(SLURM_CPUS_PER_TASK="32"):
            self.assertIn("ray_kwargs.ray_init.num_cpus=32", command)
        with self.assertRaises(subprocess.CalledProcessError) as raised:
            self.commands(SLURM_CPUS_PER_TASK="16", RAY_NUM_CPUS="24")
        self.assertIn("exceeds the 16 allocated CPUs", raised.exception.stderr)

    def test_code_reward_rejects_cpu_oversubscription(self):
        with self.assertRaises(subprocess.CalledProcessError) as raised:
            self.commands(CODE_REWARD_MAX_CONCURRENCY="8")
        self.assertIn("subprocess budget exceeds available CPUs", raised.exception.stderr)

    def test_gpu_count_follows_allocation(self):
        for command in self.commands(RUN_PROFILE="smoke", SLURM_GPUS_ON_NODE="2"):
            self.assertIn("trainer.n_gpus_per_node=2", command)
            self.assertIn("ray_kwargs.ray_init.num_cpus=24", command)

    def test_explicit_gpu_count_overrides_default(self):
        for command in self.commands(RUN_PROFILE="smoke", N_GPUS_PER_NODE="2"):
            self.assertIn("trainer.n_gpus_per_node=2", command)

    def test_profile_entry_points_select_expected_data_scale(self):
        smoke_commands = self.commands(runner=SMOKE_RUNNER)
        try_commands = self.commands(runner=TRY_RUNNER)
        full_commands = self.commands(runner=FULL_RUNNER)

        self.assertEqual(len(smoke_commands), 4)
        self.assertEqual(len(try_commands), 4)
        self.assertEqual(len(full_commands), 4)
        for command in smoke_commands:
            self.assertIn("data.train_max_samples=128", command)
            self.assertIn("trainer.total_training_steps=2", command)
            self.assertIn("actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1", command)
        for command in try_commands:
            self.assertIn("data.train_max_samples=3000", command)
            self.assertIn("trainer.total_training_steps=null", command)
            self.assertIn("data.train_batch_size=32", command)
            self.assertIn("actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1", command)
        self.assertIn("data.train_max_samples=17917", full_commands[0])
        for command in full_commands[1:]:
            self.assertIn("data.train_max_samples=-1", command)
        for command in full_commands:
            self.assertIn("actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1", command)

    def test_grpo_try_saves_before_final_only_validation(self):
        commands = self.commands(runner=GRPO_TRY_RUNNER)
        self.assertEqual(len(commands), 4)
        self.assertIn("#SBATCH --time=0", GRPO_TRY_RUNNER.read_text())
        for command in commands:
            self.assertIn("baseline_grpo", command)
            self.assertIn("data.train_max_samples=3000", command)
            self.assertIn("data.shuffle=false", command)
            self.assertIn("trainer.val_before_train=False", command)
            self.assertIn("trainer.test_freq=23", command)
            self.assertIn("trainer.save_freq=-1", command)
            self.assertIn("actor_rollout_ref.actor.checkpoint.save_contents=['hf_model']", command)
            self.assertTrue(any(arg.startswith("+trainer.final_hf_model_dir=") for arg in command))
            self.assertIn("actor_rollout_ref.actor.checkpoint.async_save=False", command)
            self.assertFalse(any("self_distillation" in arg for arg in command))

        runner_text = (ROOT / "verl/trainer/ppo/ray_trainer.py").read_text()
        save = runner_text.index("self._save_final_hf_model()", runner_text.index("if is_last_step and"))
        validate = runner_text.index("val_metrics: dict = self._validate()", save)
        self.assertLess(save, validate)

        svc_commands = self.commands(
            module="verl.model_merger.svc", runner=GRPO_TRY_RUNNER
        )
        self.assertEqual(svc_commands, [])

    def test_production_defaults_unchanged(self):
        commands = self.commands()
        for command in commands:
            self.assertIn("sdpo", command)
            self.assertIn("data.train_batch_size=32", command)
            self.assertIn("trainer.total_training_steps=null", command)
            self.assertIn("actor_rollout_ref.actor.optim.lr_warmup_steps=10", command)
        self.assertIn("data.train_max_samples=17917", commands[0])
        self.assertIn("data.train_max_samples=-1", commands[1])

    def test_code_stage_uses_normalized_train_and_eval(self):
        command = self.commands(RUN_PROFILE="smoke")[-1]
        train = next(arg for arg in command if arg.startswith("data.train_files="))
        validation = next(arg for arg in command if arg.startswith("data.val_files="))
        self.assertIn("train_data/dolci-code.parquet", train)
        self.assertNotIn("train-00000", train)
        self.assertIn("eval_data/livecodebench-v6.parquet", validation)

    def test_validation_artifacts_are_persisted_per_task(self):
        commands = self.commands(RUN_PROFILE="smoke")
        for task_number, command in enumerate(commands, start=1):
            setting = next(arg for arg in command if arg.startswith("trainer.validation_data_dir="))
            self.assertIn("/evaluation/valid/SDPO-SVC-CL-", setting)
            self.assertIn(f"-{task_number:02d}-", setting)

    def test_sample_limit_does_not_enlarge_math_unique_pool(self):
        commands = self.commands(TRAIN_SAMPLE_LIMIT="20000")
        self.assertIn("data.train_max_samples=17917", commands[0])
        self.assertIn("data.train_max_samples=20000", commands[1])

    def test_smoke_yaml_memory_settings(self):
        with (ROOT / "verl/trainer/config/sdpo_smoke.yaml").open() as source:
            config = yaml.safe_load(source)
        self.assertEqual(config["defaults"], ["sdpo", "_self_"])
        self.assertTrue(config["actor_rollout_ref"]["model"]["enable_gradient_checkpointing"])
        self.assertEqual(config["actor_rollout_ref"]["actor"]["ppo_micro_batch_size_per_gpu"], 2)
        self.assertEqual(config["data"]["val_max_samples"], 32)

        # Lengths and token budgets must remain inherited from production.
        def check_no_length_overrides(mapping):
            for key, value in mapping.items():
                self.assertNotIn("len", key)
                self.assertNotIn("token", key)
                if isinstance(value, dict):
                    check_no_length_overrides(value)

        check_no_length_overrides(config)


if __name__ == "__main__":
    unittest.main()
