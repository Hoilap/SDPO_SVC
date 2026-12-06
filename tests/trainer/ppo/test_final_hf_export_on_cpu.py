"""Exercise final HF publication without importing GPU training dependencies."""
import ast
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


class Config(dict):
    __getattr__ = dict.__getitem__


class FinalHFExportTest(unittest.TestCase):
    def setUp(self):
        tree = ast.parse((Path(__file__).resolve().parents[3] / 'verl/trainer/ppo/ray_trainer.py').read_text())
        method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_save_final_hf_model')
        namespace = {'os': os}
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<trainer>', 'exec'), namespace)
        self.export = namespace['_save_final_hf_model']
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.target = Path(self.tmp.name) / 'final'
        self.worker = Mock()
        self.trainer = SimpleNamespace(
            config=SimpleNamespace(trainer=Config(final_hf_model_dir=str(self.target), save_freq=-1),
                actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace(
                    checkpoint=SimpleNamespace(save_contents=['hf_model'])))),
            actor_rollout_wg=self.worker, global_steps=93,
        )

    def write_export(self, staging, *args, **kwargs):
        hf = Path(staging) / 'huggingface'
        hf.mkdir()
        (hf / 'config.json').write_text('{}')
        (hf / 'model.safetensors').write_bytes(b'weights')
        (Path(staging) / 'fsdp_config.json').write_text('{}')

    def test_publishes_only_hf_files(self):
        self.worker.save_checkpoint.side_effect = self.write_export
        self.export(self.trainer)
        self.assertEqual({p.name for p in self.target.iterdir()}, {'config.json', 'model.safetensors'})
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [self.target])
        self.assertEqual(self.worker.save_checkpoint.call_args.args[2], 93)

    def test_refuses_overwrite(self):
        self.target.mkdir()
        with self.assertRaises(FileExistsError):
            self.export(self.trainer)
        self.worker.save_checkpoint.assert_not_called()

    def test_step_export_remains_after_stage_boundary_export(self):
        self.worker.save_checkpoint.side_effect = self.write_export
        step_target = Path(self.tmp.name) / 'checkpoints' / 'global_step_10'
        self.trainer.global_steps = 10
        self.export(self.trainer, step_target)
        self.trainer.global_steps = 50
        self.export(self.trainer)

        self.assertEqual([call.args[2] for call in self.worker.save_checkpoint.call_args_list], [10, 50])
        for target in (step_target, self.target):
            self.assertTrue((target / 'model.safetensors').is_file())

    def test_rejects_sharded_save_config(self):
        self.trainer.config.actor_rollout_ref.actor.checkpoint.save_contents = ['model', 'extra']
        with self.assertRaises(ValueError):
            self.export(self.trainer)
        self.worker.save_checkpoint.assert_not_called()

    def test_failed_export_is_not_published(self):
        self.worker.save_checkpoint.side_effect = RuntimeError('worker failed')
        with self.assertRaises(RuntimeError):
            self.export(self.trainer)
        self.assertFalse(self.target.exists())

    def test_incomplete_export_is_not_published(self):
        def incomplete(staging, *args, **kwargs):
            (Path(staging) / 'huggingface').mkdir()
        self.worker.save_checkpoint.side_effect = incomplete
        with self.assertRaises(RuntimeError):
            self.export(self.trainer)
        self.assertFalse(self.target.exists())


if __name__ == '__main__':
    unittest.main()
