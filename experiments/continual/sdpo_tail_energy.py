"""Two-stage SDPO with a per-matrix cumulative-update energy threshold."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from experiments.continual.math_tail_update import replace
from experiments.continual.math_warmup_ab import digest, training_command, validate_model


STEPS = 50
EPOCHS = 1
SEED = 42
WARMUP = 10
LEARNING_RATE = 1e-6
OPTIMIZER_OPTIONS = {"tail_energy_fraction": 0.5, "tail_gamma": 1.1, "tail_interval": 10}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True, help="Manager repository holding the training data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    repository, output = args.repository.resolve(), args.output.resolve()
    source = Path(__file__).resolve().parents[2]
    if Path.cwd() != source:
        parser.error("Run from the isolated source directory")

    base = repository.parent / "model/Qwen3-4B-Instruct-2507"
    individual_math = repository / "outputs/sdpo_cl_try/124450/eval_data"
    math_validation = [individual_math / f"{name}.parquet" for name in ("aime24", "aime25", "math500")]
    science_dirs = [repository / "datasets/sciknoweval" / subject
                    for subject in ("biology", "chemistry", "material", "physics")]
    science_validation = [path / "test.parquet" for path in science_dirs]
    science_validation.append(repository / "outputs/causal_tail_seed1/118343/data/normalized/gpqa_diamond.parquet")
    datasets = {
        "math": ([repository / "datasets/cl/math/DAPO-Math-17k/data/dapo-math-17k.parquet"], math_validation),
        "science": ([path / "train.parquet" for path in science_dirs], math_validation + science_validation),
    }

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    validate_model(base)
    commands, configs = {}, {}
    models = {"math": base, "science": output / "hf_models/01-math"}
    for stage, (train, validation) in datasets.items():
        save_interval = 10 if stage == "math" else STEPS
        checkpoint_steps = list(range(save_interval, STEPS + 1, save_interval))
        os.environ.update(TASK=stage, EXPERIMENT=f"sdpo-tail-energy50-{stage}{STEPS}")
        command = training_command(source, output, stage, models[stage], list(map(str, train)),
                                   list(map(str, validation)), SEED, WARMUP)
        commands[stage] = replace(command, {
            "actor_rollout_ref.actor.strategy": "fsdp",
            "actor_rollout_ref.actor.fsdp_config.use_orig_params": "False",
            "actor_rollout_ref.actor.fsdp_config.reshard_after_forward": "True",
            "actor_rollout_ref.actor.fsdp_config.model_dtype": "fp32",
            "actor_rollout_ref.model.lora_rank": "0",
            "actor_rollout_ref.actor.policy_loss.loss_mode": "sdpo",
            "actor_rollout_ref.actor.optim.lr": str(LEARNING_RATE),
            "actor_rollout_ref.actor.optim.optimizer": "TailAdamW",
            "actor_rollout_ref.actor.optim.optimizer_impl": "verl.utils.tail_adamw",
            "actor_rollout_ref.actor.optim.override_optimizer_config": json.dumps(OPTIMIZER_OPTIONS).replace('"', ""),
            "trainer.group_name": f"sdpo-tail-energy50-m{STEPS}-s{STEPS}",
            "trainer.experiment_name": os.environ["EXPERIMENT"],
            "trainer.total_epochs": str(EPOCHS),
            "trainer.total_training_steps": str(STEPS),
            "trainer.save_freq": str(save_interval),
            "+trainer.warmup_checkpoint_steps": json.dumps(checkpoint_steps),
            "trainer.max_actor_ckpt_to_keep": str(len(checkpoint_steps)),
        })
        with initialize_config_dir(version_base=None, config_dir=str(source / "verl/trainer/config")):
            config = compose(config_name="sdpo", overrides=commands[stage][5:])
        actor, rollout = config.actor_rollout_ref.actor, config.actor_rollout_ref.rollout
        assert config.trainer.total_training_steps == STEPS and config.trainer.total_epochs == EPOCHS
        assert list(config.trainer.warmup_checkpoint_steps) == checkpoint_steps
        assert config.trainer.save_freq == save_interval
        assert config.trainer.max_actor_ckpt_to_keep == len(checkpoint_steps)
        assert not config.trainer.get("remove_previous_ckpt_in_save", False)
        assert config.trainer.resume_mode == "disable" and "optimizer" not in actor.checkpoint.load_contents
        assert actor.strategy == "fsdp" and not actor.fsdp_config.use_orig_params
        assert actor.fsdp_config.reshard_after_forward and actor.fsdp_config.model_dtype == "fp32"
        assert actor.fsdp_config.fsdp_size in (-1, 4) and config.trainer.n_gpus_per_node == 4
        assert config.actor_rollout_ref.model.lora_rank == 0 and actor.policy_loss.loss_mode == "sdpo"
        assert str(models[stage]) == config.actor_rollout_ref.model.path == actor.self_distillation.teacher_path
        assert actor.self_distillation.teacher_init_alpha == 1.0 and actor.self_distillation.teacher_update_rate == 0.05
        assert actor.self_distillation.teacher_regularization == "ema" and actor.self_distillation.alpha == 0.5
        assert actor.self_distillation.distillation_topk == 100 and actor.self_distillation.distillation_add_tail
        assert actor.optim.optimizer == "TailAdamW" and actor.optim.optimizer_impl == "verl.utils.tail_adamw"
        assert OmegaConf.to_container(actor.optim.override_optimizer_config) == OPTIMIZER_OPTIONS
        assert actor.optim.lr == LEARNING_RATE and actor.optim.lr_warmup_steps == WARMUP
        assert actor.optim.lr_scheduler_type == "constant" and actor.optim.weight_decay == 0.01
        assert list(actor.optim.betas) == [0.9, 0.999] and actor.optim.clip_grad == 1.0
        assert actor.ppo_epochs == 1 and actor.ppo_mini_batch_size == config.data.train_batch_size == 32
        assert actor.ppo_micro_batch_size_per_gpu == 1
        assert rollout.n == 4 and rollout.tensor_model_parallel_size == 2
        assert config.data.train_max_samples == 3000 and config.data.seed == SEED
        assert config.data.shuffle == (stage == "science")
        assert config.data.max_prompt_length == config.data.max_response_length == 2048
        configs[stage] = config

    plan = {
        "steps_per_stage": STEPS,
        "epochs_per_stage_limit": EPOCHS,
        "optimizer": OPTIMIZER_OPTIONS,
        "commands": commands,
        "code_sha256": {str(path.relative_to(source)): digest(path) for path in (
            Path(__file__).resolve(), source / "verl/utils/tail_adamw.py",
            source / "experiments/continual/sdpo_tail_energy.sbatch",
        )},
        "data": {str(path): [path.stat().st_size, path.stat().st_mtime_ns]
                 for train, validation in datasets.values() for path in train + validation},
    }
    audit = output / "preflight.json"
    if args.preflight_only:
        from data.preflight_rl_dataset import validate_group
        from verl.utils import hf_processor, hf_tokenizer
        from verl.utils.dataset.rl_dataset import get_dataset_class

        tokenizer = hf_tokenizer(str(base))
        processor = hf_processor(str(base), use_fast=True)
        effective_rows = {}
        for stage, (train, validation) in datasets.items():
            config = configs[stage]
            validate_group(f"{stage} training", train)
            validate_group(f"{stage} validation", validation)
            dataset = get_dataset_class(config.data)(
                data_files=list(map(str, train)), tokenizer=tokenizer, processor=processor,
                config=config.data, max_samples=config.data.train_max_samples,
            )
            batch_size = config.data.get("gen_batch_size", config.data.train_batch_size)
            batches_per_epoch = len(dataset) // batch_size
            assert batches_per_epoch * EPOCHS >= STEPS, (stage, len(dataset), batches_per_epoch)
            effective_rows[stage] = len(dataset)
            (output / f"{stage}_config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
            print(f"CONFIG VERIFIED {stage}: {len(dataset)} eligible prompts, {batches_per_epoch} batches/epoch, "
                  f"{STEPS} steps, TailAdamW {OPTIMIZER_OPTIONS}", flush=True)
        audit.write_text(json.dumps({"plan": plan, "eligible_prompts": effective_rows}, indent=2) + "\n")
        print("PREFLIGHT PASSED", flush=True)
        return

    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Submit training through Slurm")
    assert json.loads(audit.read_text())["plan"] == plan, "Launch does not match verified plan"
    with (output / "started.json").open("x") as stream:
        json.dump({"job_id": os.environ["SLURM_JOB_ID"]}, stream)
    (output / "wandb").mkdir()
    os.environ.update(WANDB_MODE="offline", WANDB_DIR=str(output / "wandb"))
    for number, stage in enumerate(datasets, 1):
        os.environ.update(TASK=stage, EXPERIMENT=f"sdpo-tail-energy50-{stage}{STEPS}")
        validate_model(models[stage])
        print(f"START TRAIN {stage}: {STEPS} steps, stage reference {models[stage]}", flush=True)
        subprocess.run(commands[stage], check=True)
        checkpoint = output / "checkpoints" / stage / f"global_step_{STEPS}/actor"
        model = output / "hf_models" / f"{number:02d}-{stage}"
        subprocess.run([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                        "--local_dir", str(checkpoint), "--target_dir", str(model)], check=True)
        validate_model(model)
        print(f"STAGE COMPLETE {stage}: {model}", flush=True)
    print("COMPLETE " + str(output), flush=True)


if __name__ == "__main__":
    main()
