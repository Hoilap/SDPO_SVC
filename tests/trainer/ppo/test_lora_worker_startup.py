"""LoRA patches must load after Ray assigns each actor's visible GPU."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[3]


class LoRAWorkerStartupTests(unittest.TestCase):
    def run_isolated(self, script):
        result = subprocess.run(
            [sys.executable, '-c', script], cwd=ROOT,
            env=dict(os.environ, PYTHONPATH=str(ROOT)), text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_entrypoint_and_command_do_not_import_cuda_libraries(self):
        self.run_isolated('''
import importlib.abc
import sys

class BlockAccelerators(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'verl', 'ray'}:
            raise AssertionError('Premature accelerator import: ' + fullname)

sys.meta_path.insert(0, BlockAccelerators())
from experiments.continual import lora_sdpo_train, lora_study
command = lora_study.lora_command([
    sys.executable, '-m', 'experiments.continual.warmup_ab_train',
])
assert 'actor_rollout_ref.model.external_lib=experiments.continual.lora_worker_patch' in command
assert not any('worker_process_setup_hook' in arg for arg in command)
''')

    def test_patch_installation_waits_for_model_extension_import(self):
        self.run_isolated('''
import importlib
from experiments.continual import lora_sdpo_train

calls = []
lora_sdpo_train.install = lambda: calls.append('installed')
assert calls == []
importlib.import_module('experiments.continual.lora_worker_patch')
assert calls == ['installed']
''')


if __name__ == '__main__':
    unittest.main()
