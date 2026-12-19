"""Shared full stage test for continual and tail-causal experiments."""

import argparse
from collections import Counter
import getpass
import json
from pathlib import Path
import os
import subprocess
import sys

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def resolve_gpu_layout(visible_gpus, allocated_gpus, requested_gpus, tensor_parallel_size):
    available_gpus = min(visible_gpus, allocated_gpus) if allocated_gpus is not None else visible_gpus
    if available_gpus < 1:
        raise ValueError("Evaluation requires a CUDA GPU, but none are visible within the allocation")
    num_gpus = available_gpus if requested_gpus is None else requested_gpus
    if num_gpus > available_gpus:
        raise ValueError(
            f"Requested {num_gpus} GPUs but only {available_gpus} are available "
            f"(CUDA visible: {visible_gpus}, Slurm allocated: {allocated_gpus})"
        )
    if num_gpus % tensor_parallel_size:
        raise ValueError(
            f"Evaluation uses {num_gpus} GPUs, which must be divisible by "
            f"--tensor-parallel-size={tensor_parallel_size}"
        )
    return num_gpus


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--val-files", nargs="+", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--scorer", default="verl/utils/reward_score/feedback/__init__.py")
    parser.add_argument(
        "--dump-generations", action="store_true",
        default=os.environ.get("EVAL_DUMP_GENERATIONS", "false").lower() in {"1", "true", "yes"},
    )
    parser.add_argument("--agent-loop-workers", type=int, default=int(os.environ.get("EVAL_AGENT_LOOP_WORKERS", "8")))
    parser.add_argument("--response-length", type=int, default=2048)
    parser.add_argument("--validation-reward-workers", type=int, default=0,
                        help="Enable overlapping generation and rule scoring with this many Ray workers.")
    parser.add_argument("--gpus-per-node", type=int, help="Defaults to the GPUs visible within the Slurm allocation.")
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    args = parser.parse_args()
    if args.tensor_parallel_size < 1 or (args.gpus_per_node is not None and args.gpus_per_node < 1):
        parser.error("GPU and tensor parallel sizes must be positive")
    if not args.preflight_only:
        import torch

        slurm_gpus = os.environ.get("SLURM_GPUS_ON_NODE", "")
        allocated_gpus = int(slurm_gpus) if slurm_gpus.isdecimal() else None
        try:
            num_gpus = resolve_gpu_layout(
                torch.cuda.device_count(), allocated_gpus, args.gpus_per_node, args.tensor_parallel_size
            )
        except ValueError as error:
            parser.error(str(error))
        print(f"Evaluation resources: {num_gpus} GPU(s), tensor parallel size {args.tensor_parallel_size}", flush=True)
    if args.agent_loop_workers < 1:
        parser.error("--agent-loop-workers must be positive")
    if args.response_length < 1 or args.validation_reward_workers < 0:
        parser.error("--response-length must be positive and --validation-reward-workers cannot be negative")
    manifest = {"stages": [{"name": args.name, "model": args.model, "val_files": args.val_files}]}
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    cache = {}
    plans = []
    for stage in manifest["stages"]:
        model = Path(stage["model"])
        assert (model / "config.json").is_file(), model
        assert list(model.glob("*.safetensors")), model
        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        counts = Counter()
        longest = 0
        for file in stage["val_files"]:
            # Include tokenizer identity in the cache; every boundary is checked.
            key = (file, tokenizer.backend_tokenizer.to_str())
            if key not in cache:
                rows = pq.read_table(file, columns=["prompt", "data_source"]).to_pylist()
                file_counts = Counter()
                file_longest = 0
                for row in rows:
                    prompt = tokenizer.apply_chat_template(
                        row["prompt"], tokenize=False, add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    length = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
                    file_longest = max(file_longest, length)
                    file_counts[row["data_source"]] += 1
                cache[key] = (file_counts, file_longest)
            file_counts, file_longest = cache[key]
            counts.update(file_counts)
            longest = max(longest, file_longest)
        # Retain all examples, including those previously filtered above 2048.
        max_prompt = max(2048, ((longest + 127) // 128) * 128)
        plan = dict(stage, counts=dict(counts), questions=sum(counts.values()),
                    responses=sum(counts.values()) * 8, longest_prompt=longest,
                    max_prompt_length=max_prompt, max_response_length=args.response_length)
        plans.append(plan)
        print("FULL TEST PREFLIGHT " + json.dumps(plan), flush=True)
    (root / "plan.json").write_text(json.dumps(plans, indent=2) + "\n")
    if args.preflight_only:
        return
    for plan in plans:
        out = root / plan["name"]
        if (out / "0.metrics.json").exists():
            raise FileExistsError(f"Refusing to overwrite completed evaluation: {out}")
        env = dict(os.environ, USER=os.environ.get("USER") or getpass.getuser(),
                   TASK="evaluation", EXPERIMENT="full-test-" + plan["name"],
                   VLLM_USE_V1="1", TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="2")
        train_file = max(plan["val_files"], key=lambda file: pq.read_metadata(file).num_rows)
        command = [sys.executable, "-m", "verl.trainer.main_ppo", "--config-name", "baseline_grpo",
            "ray_kwargs.ray_init.num_cpus=24",
            "data.train_files=" + json.dumps([train_file]),
            "data.train_max_samples=32", "data.shuffle=False",
            "data.val_files=" + json.dumps(plan["val_files"]),
            "data.val_max_samples=-1", "data.training_val_fraction=1.0",
            "data.filter_overlong_prompts=False", "data.truncation=error",
            "data.max_prompt_length=" + str(plan["max_prompt_length"]),
            "data.max_response_length=" + str(plan["max_response_length"]), "data.val_batch_size=8",
            "data.dataloader_num_workers=2",
            "max_model_len=" + str(plan["max_prompt_length"] + plan["max_response_length"]),
            "actor_rollout_ref.model.path=" + plan["model"],
            f"actor_rollout_ref.rollout.tensor_model_parallel_size={args.tensor_parallel_size}",
            "actor_rollout_ref.rollout.agent.num_workers=" + str(args.agent_loop_workers),
            "actor_rollout_ref.rollout.val_kwargs.n=8",
            "actor_rollout_ref.rollout.val_kwargs.temperature=0.6",
            "actor_rollout_ref.rollout.val_kwargs.top_p=0.95",
            "actor_rollout_ref.rollout.val_kwargs.top_k=-1",
            "actor_rollout_ref.rollout.val_kwargs.do_sample=True",
            "trainer.val_only=True", "trainer.val_before_train=True",
            "trainer.resume_mode=disable", "trainer.logger=['console']",
            f"trainer.n_gpus_per_node={num_gpus}", "trainer.nnodes=1",
            "trainer.validation_dump_generations=" + str(args.dump_generations),
            "trainer.validation_data_dir=" + str(out),
            "trainer.default_local_dir=" + str(root / "runtime" / plan["name"]),
            "custom_reward_function.path=" + str(Path(args.scorer).resolve()),
            "reward_model.launch_reward_fn_async=False"]
        if args.validation_reward_workers:
            command.extend([
                "++trainer.validation_pipeline=True",
                "++trainer.validation_reward_num_workers=" + str(args.validation_reward_workers),
                "reward_model.enable=False", "reward_model.use_reward_loop=False",
            ])
        out.mkdir(parents=True, exist_ok=True)
        (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        (out / "invocation.json").write_text(json.dumps(command, indent=2) + "\n")
        print("START FULL TEST " + plan["name"], flush=True)
        subprocess.run(command, env=env, check=True)
        result = json.loads((out / "0.metrics.json").read_text())
        assert result["num_samples"] == plan["responses"], (plan, result["num_samples"])
        if "samples_by_source" in result:
            assert result["questions_by_source"] == plan["counts"], (plan, result["questions_by_source"])
            expected_samples = {name: count * 8 for name, count in plan["counts"].items()}
            assert result["samples_by_source"] == expected_samples, (expected_samples, result["samples_by_source"])
        result.update(evaluation_kind="test", sampling_fraction=1.0, num_questions=plan["questions"],
                      responses_per_question=8, questions_by_source=plan["counts"])
        (out / "0.metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print("COMPLETE FULL TEST " + plan["name"], flush=True)


if __name__ == "__main__":
    main()
