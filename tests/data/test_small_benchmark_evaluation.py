"""Exercise the evaluator command with tiny benchmarks and a real drop-last loader."""

import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest
from torch.utils.data import DataLoader

from experiments.continual.sdpo_full_50_50_50_20 import evaluation_command


@pytest.mark.parametrize("questions", [1, 30, 32, 500])
def test_val_only_small_benchmark_keeps_training_loader_nonempty(monkeypatch, tmp_path, questions):
    tokenizer = types.SimpleNamespace(
        backend_tokenizer=types.SimpleNamespace(to_str=lambda: "tokenizer"),
        apply_chat_template=lambda *a, **k: "prompt",
    )
    class Tokenizer:
        backend_tokenizer = tokenizer.backend_tokenizer
        apply_chat_template = staticmethod(tokenizer.apply_chat_template)

        def __call__(self, *args, **kwargs):
            return {"input_ids": [1, 2, 3]}

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: Tokenizer())
    parquet = types.ModuleType("pyarrow.parquet")
    parquet.read_metadata = lambda p: types.SimpleNamespace(num_rows=questions)
    parquet.read_table = lambda *a, **k: types.SimpleNamespace(to_pylist=lambda: [
        {"prompt": [], "data_source": "math"} for _ in range(questions)])
    arrow = types.ModuleType("pyarrow")
    arrow.parquet = parquet
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "pyarrow", arrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet)
    path = Path(__file__).parents[2] / "experiments/continual/warmup_ab_evaluate.py"
    spec = importlib.util.spec_from_file_location("small_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"test")

    def run(command, **kwargs):
        values = dict(item.lstrip("+").split("=", 1) for item in command[5:])
        assert values["trainer.val_only"] == "True"
        assert values["data.val_max_samples"] == "-1"
        assert values["actor_rollout_ref.rollout.val_kwargs.n"] == "8"
        selected = min(32, questions)
        loader = DataLoader(list(range(selected)), batch_size=int(values.get("data.gen_batch_size", 32)),
                            drop_last=True)
        assert len(loader) >= 1, "Regression: Train dataloader is empty"
        assert values["data.val_batch_size"] == "8"
        assert values["data.max_response_length"] == "8192"
        assert int(values["max_model_len"]) == int(values["data.max_prompt_length"]) + 8192
        output = Path(values["trainer.validation_data_dir"])
        (output / "0.metrics.json").write_text(json.dumps({"num_samples": questions * 8}))

    monkeypatch.setattr(module.subprocess, "run", run)
    command = evaluation_command(tmp_path, model, "aime24", ["aime24.parquet"])
    assert "--max-response-length" not in command  # Frozen evaluators reject the option.
    monkeypatch.setattr(sys, "argv", command[1:])
    module.main()
    result = json.loads((tmp_path / "sdpo/evaluation/aime24/0.metrics.json").read_text())
    assert result["num_questions"] == questions
    assert result["num_samples"] == 8 * questions
