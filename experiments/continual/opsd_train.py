"""Answer-conditioned OPSD: one student rollout, full-vocabulary reverse KL.

The teacher is a stop-gradient copy synchronized with the current student after
each optimizer update (EMA rate 1). No environment scorer or success filtering
is used. Patches are scoped to this recipe's Ray trainer process.
"""

from contextlib import contextmanager
from pathlib import Path


def teacher_messages(raw_prompts, reward_models):
    """Only the teacher sees ground truth; preserve the student's system turns."""
    if len(raw_prompts) != len(reward_models):
        raise ValueError("Prompt and ground-truth batch sizes differ")
    messages = []
    for prompt, reward_model in zip(raw_prompts, reward_models):
        if not len(prompt) or prompt[-1]["role"] != "user":
            raise ValueError("OPSD expects a final user question")
        answer = reward_model.get("ground_truth")
        if answer is None or not str(answer).strip() or isinstance(answer, (dict, list)):
            raise ValueError("OPSD requires a nonempty scalar ground-truth answer")
        question = prompt[-1]["content"]
        if not isinstance(question, str):
            raise ValueError("Math OPSD requires text questions")
        text = (
            f"{question}\n\n"
            "The verified final answer to this problem is:\n"
            f"=== Reference Answer Begin ===\n{answer}\n=== Reference Answer End ===\n\n"
            "Use this reference answer to understand the problem. Now solve the "
            "original question using your own reasoning, explain the steps, and "
            "put the final answer within \\boxed{}.\n"
        )
        messages.append(list(prompt[:-1]) + [{"role": "user", "content": text}])
    return messages


def build_opsd_batch(trainer, batch, reward_tensor=None, reward_extra_infos_dict=None):
    """Teacher-force exactly the sampled student response; accept every sample."""
    import torch
    from verl import DataProto
    from verl.utils.model import compute_position_id_with_mask

    config = trainer.config.actor_rollout_ref.actor.self_distillation
    messages = teacher_messages(batch.non_tensor_batch["raw_prompt"],
                                batch.non_tensor_batch["reward_model"])
    template_kwargs = dict(trainer.config.data.get("apply_chat_template_kwargs") or {})
    prompts = trainer.tokenizer.apply_chat_template(
        messages, tokenize=True, return_tensors="pt", return_dict=True,
        continue_final_message=False, add_generation_prompt=True,
        max_length=config.max_reprompt_len, padding=True, truncation=False,
        **template_kwargs,
    )
    if prompts["input_ids"].shape[1] > config.max_reprompt_len:
        raise ValueError("OPSD teacher prompt exceeds max_reprompt_len; do not truncate reference answers")
    responses = batch.batch["responses"]
    response_mask = batch.batch["response_mask"]
    prompt_ids = prompts["input_ids"].to(responses.device)
    prompt_mask = prompts["attention_mask"].to(responses.device)
    attention = torch.cat([prompt_mask, response_mask], dim=1)
    tensors = {
        "teacher_input_ids": torch.cat([prompt_ids, responses], dim=1),
        "teacher_attention_mask": attention,
        "teacher_position_ids": compute_position_id_with_mask(attention),
        "self_distillation_mask": torch.ones(responses.shape[0], device=responses.device),
    }
    return DataProto.from_dict(tensors=tensors), {
        "opsd/ground_truth_fraction": 1.0,
        "opsd/environment_scoring_enabled": 0.0,
        "opsd/rejection_sampling_enabled": 0.0,
        "self_distillation/reprompt_sample_fraction": 1.0,
    }


def unused_score(*args, **kwargs):
    """Fail if the environment reward hook is reached unexpectedly."""
    raise RuntimeError("OPSD must not call an environment scorer")


def no_environment_reward(trainer, batch, reward_fn=None, return_dict=False, sum_reward=False):
    """Zero placeholders satisfy the generic trainer; loss uses no rewards."""
    import torch
    rewards = torch.zeros_like(batch.batch["response_mask"], dtype=torch.float32)
    if sum_reward:
        rewards = rewards.sum(-1)
    if return_dict:
        return {"reward_tensor": rewards, "reward_extra_info": {}}
    return rewards if sum_reward else (rewards, {})


@contextmanager
def opsd_trainer_methods(trainer_class, selected_steps):
    originals = {name: getattr(trainer_class, name) for name in (
        "_maybe_build_self_distillation_batch", "_compute_or_extract_reward", "_save_checkpoint")}

    def save_selected(trainer):
        if trainer.global_steps in selected_steps:
            return originals["_save_checkpoint"](trainer)

    trainer_class._maybe_build_self_distillation_batch = build_opsd_batch
    trainer_class._compute_or_extract_reward = no_environment_reward
    trainer_class._save_checkpoint = save_selected
    try:
        yield
    finally:
        for name, method in originals.items():
            setattr(trainer_class, name, method)


def main():
    import hydra
    import ray
    from verl.trainer.main_ppo import TaskRunner, run_ppo
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.utils.device import auto_set_device

    class OPSDTaskRunner(TaskRunner):
        def run(self, config):
            print("OPSD: n=1, exact full-vocabulary reverse KL, answer-conditioned "
                  "current-weight teacher, no environment scoring or rejection", flush=True)
            with opsd_trainer_methods(RayPPOTrainer, set(config.trainer.warmup_checkpoint_steps)):
                return super().run(config)

    @hydra.main(config_path=str(Path(__file__).resolve().parents[2] / "verl/trainer/config"),
                config_name="sdpo", version_base=None)
    def run(config):
        auto_set_device(config)
        run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(OPSDTaskRunner))

    run()


if __name__ == "__main__":
    main()
