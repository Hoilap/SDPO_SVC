"""Copy the verified reference runtime and install the reviewed experiment overlays."""

import shutil
import sys
from pathlib import Path

from sdpo_full_50_50_50_20 import digest, read, write


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
OVERLAY = ROOT / "overlay"


def replace(path, before, after):
    text = path.read_text()
    if text.count(before) != 1:
        raise ValueError(f"Expected exactly one occurrence in {path}: {before}")
    path.write_text(text.replace(before, after, 1))


def prepare(reference):
    frozen = reference / "source"
    for name, checksum in read(reference / "source_snapshot.json")["source_sha256"].items():
        assert digest(frozen / name) == checksum, name
    shutil.copytree(frozen, SOURCE, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
    for path in OVERLAY.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".yaml"}:
            target = SOURCE / path.relative_to(OVERLAY)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    trainer = SOURCE / "verl/trainer/ppo/ray_trainer.py"
    replace(trainer, "from verl.trainer.ppo import core_algos\n",
            "from verl.trainer.ppo import core_algos\n"
            "from verl.trainer.ppo.sdpo_group import compute_sdpo_group_weights\n")
    start = '        uids = set(batch.non_tensor_batch["uid"])\n'
    replace(trainer, start, (OVERLAY / "group_weights.txt").read_text() + start)
    replace(trainer,
            '            "self_distillation/reprompt_sample_fraction": self_distillation_mask.float().mean().item(),\n',
            '            "self_distillation/reprompt_sample_fraction": self_distillation_mask.float().mean().item(),\n'
            '            **group_metrics,\n')
    replace(trainer, '            "self_distillation_mask": self_distillation_mask,\n',
            '            "self_distillation_mask": self_distillation_mask,\n'
            '            **group_tensors,\n')
    replace(trainer, '                "pipeline_timing": pipeline_timing,\n',
            '                "pipeline_timing": dict(pipeline_timing, enabled=pipeline_enabled),\n'
            '                "questions_by_source": {\n'
            '                    str(source): len({uid for src, uid in zip(data_sources, sample_uids, strict=True)\n'
            '                                      if src == source}) for source in set(data_sources)\n'
            '                },\n'
            '                "generations_by_source": {str(source): int((data_sources == source).sum())\n'
            '                                          for source in set(data_sources)},\n')
    merger = SOURCE / "verl/model_merger"
    fsdp = merger / "fsdp_model_merger.py"
    replace(fsdp, "                    state_dict[key].append(tensor._local_tensor.bfloat16())",
            "                    shard = tensor._local_tensor\n"
            "                    assert shard.dtype == torch.float32, (key, shard.dtype)\n"
            "                    state_dict[key].append(shard)")
    replace(fsdp, "                    state_dict[key].append(tensor.bfloat16())",
            "                    assert tensor.dtype == torch.float32, (key, tensor.dtype)\n"
            "                    state_dict[key].append(tensor)")
    replace(merger / "base_model_merger.py",
            "self.model_config, torch_dtype=torch.bfloat16, trust_remote_code=self.config.trust_remote_code",
            "self.model_config, torch_dtype=torch.float32, trust_remote_code=self.config.trust_remote_code")
    evaluator = SOURCE / "experiments/continual/warmup_ab_evaluate.py"
    replace(evaluator, '            "++trainer.validation_pipeline=True",',
            '            "reward_model.enable=False", "reward_model.use_reward_loop=False",\n'
            '            "++trainer.validation_pipeline=True",')
    replace(evaluator, '        assert result["num_samples"] == plan["responses"], (plan, result["num_samples"])\n',
            '        assert result["num_samples"] == plan["responses"], (plan, result["num_samples"])\n'
            '        assert result["questions_by_source"] == plan["counts"], (plan, result)\n'
            '        assert result["generations_by_source"] == {key: n * 8 for key, n in plan["counts"].items()}\n')
    for path in SOURCE.rglob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    shutil.copy2(reference / "reference_study.json", ROOT / "reference_study.json")
    shutil.copy2(reference / "audit/math_train_command.json", ROOT / "reference_train_command.json")
    write(ROOT / "source_snapshot.json", dict(reference=str(reference), source_sha256={
        str(path.relative_to(SOURCE)): digest(path) for path in sorted(SOURCE.rglob("*")) if path.is_file()
    }))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve())
