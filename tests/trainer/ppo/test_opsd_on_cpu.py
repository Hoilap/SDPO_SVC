"""Numerical and data-flow checks for answer-conditioned reverse-KL OPSD."""

import importlib.util
import math
from types import SimpleNamespace
import unittest

from experiments.continual.analyze_opsd_spectra import component_metrics
from experiments.continual.opsd_train import (
    build_opsd_batch, no_environment_reward, opsd_trainer_methods, teacher_messages, unused_score,
)


class OPSDPureTests(unittest.TestCase):
    def test_ground_truth_context_and_student_unchanged(self):
        prompt = [{"role": "system", "content": "system"}, {"role": "user", "content": "2+2?"}]
        teacher = teacher_messages([prompt], [{"ground_truth": "4"}])[0]
        self.assertEqual(teacher[0], prompt[0])
        self.assertIn("Reference Answer Begin ===\n4\n", teacher[-1]["content"])
        self.assertEqual(prompt[-1]["content"], "2+2?")
        self.assertIn("\n0\n", teacher_messages([prompt], [{"ground_truth": 0}])[0][-1]["content"])
        with self.assertRaises(ValueError):
            teacher_messages([prompt], [{"ground_truth": ""}])

    def test_patches_restore_on_failure(self):
        class Trainer:
            _maybe_build_self_distillation_batch = object()
            _compute_or_extract_reward = object()
            _save_checkpoint = object()
        original = Trainer._maybe_build_self_distillation_batch
        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            with opsd_trainer_methods(Trainer, {93}):
                self.assertIs(Trainer._maybe_build_self_distillation_batch, build_opsd_batch)
                self.assertIs(Trainer._compute_or_extract_reward, no_environment_reward)
                raise RuntimeError("deliberate")
        self.assertIs(Trainer._maybe_build_self_distillation_batch, original)
        with self.assertRaises(RuntimeError):
            unused_score()

    def test_pooled_components_known_spectrum(self):
        metrics = component_metrics([{"singular_values": [4., 3., 2., 1.], "rank_slots": 4}])
        self.assertAlmostEqual(metrics["full_norm"], math.sqrt(30))
        self.assertAlmostEqual(metrics["top1_norm"], 4)
        self.assertAlmostEqual(metrics["bottom50_energy_fraction"], 5/30)
        self.assertAlmostEqual(metrics["top1_norm_ratio"], math.sqrt(16/30))
        self.assertEqual(metrics["bottom10_norm"], 0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
class OPSDTorchTests(unittest.TestCase):
    def test_full_vocab_reverse_kl_direction_and_gradient(self):
        import torch
        from verl.trainer.ppo.core_algos import compute_self_distillation_loss
        logits = torch.tensor([[[1., -1., 0.], [0., 2., -2.]]], requires_grad=True)
        teacher_logits = torch.tensor([[[0., 1., -1.], [-2., 0., 2.]]], requires_grad=True)
        logp = logits.log_softmax(-1)
        logq = teacher_logits.log_softmax(-1).detach()
        mask = torch.tensor([[1., 0.]])
        cfg = SimpleNamespace(full_logit_distillation=True, alpha=1., distillation_topk=None,
                              gradient_mode="direct", sequence_reward_reduction="mean", is_clip=None)
        loss, _ = compute_self_distillation_loss(logp[..., 0], logq[..., 0], mask, cfg,
                                                student_all_log_probs=logp, teacher_all_log_probs=logq)
        expected = ((logp.exp() * (logp-logq)).sum(-1)*mask).sum()/mask.sum()
        torch.testing.assert_close(loss, expected)
        actual_grad, = torch.autograd.grad(loss, logits, retain_graph=True)
        expected_grad, = torch.autograd.grad(expected, logits)
        torch.testing.assert_close(actual_grad, expected_grad)
        self.assertIsNone(teacher_logits.grad)
        self.assertFalse(actual_grad[:, 1].any())

    def test_same_student_trajectory_all_samples_no_environment(self):
        import numpy as np
        import torch
        from verl import DataProto
        from omegaconf import OmegaConf
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return {"input_ids": torch.tensor([[0, 10, 11], [12, 13, 14]]),
                        "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]])}
        raw = np.empty(2, dtype=object)
        raw[:] = [[{"role": "user", "content": "question-a"}], [{"role": "user", "content": "question-b"}]]
        reward_models = np.empty(2, dtype=object)
        reward_models[:] = [{"ground_truth": "4"}, {"ground_truth": "9"}]
        batch = DataProto.from_dict(tensors={"responses": torch.tensor([[20, 21], [22, 0]]),
                                            "response_mask": torch.tensor([[1, 1], [1, 0]])},
                                    non_tensors={"raw_prompt": raw, "reward_model": reward_models})
        trainer = SimpleNamespace(tokenizer=Tokenizer(), config=OmegaConf.create({
            "actor_rollout_ref": {"actor": {"self_distillation": {"max_reprompt_len": 100}}},
            "data": {"apply_chat_template_kwargs": {"enable_thinking": False}}}))
        result, metrics = build_opsd_batch(trainer, batch, torch.zeros(2, 2), {"feedback": ["ignore", "ignore"]})
        torch.testing.assert_close(result.batch["teacher_input_ids"][:, -2:], batch.batch["responses"])
        torch.testing.assert_close(result.batch["teacher_attention_mask"][:, -2:], batch.batch["response_mask"])
        self.assertTrue(result.batch["self_distillation_mask"].all())
        self.assertEqual(metrics["opsd/environment_scoring_enabled"], 0)
        rewards, extras = no_environment_reward(trainer, batch, reward_fn=unused_score)
        self.assertFalse(rewards.any())
        self.assertEqual(extras, {})


if __name__ == "__main__":
    unittest.main()
