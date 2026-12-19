"""Validate and install checkpoint-only changes while job 668901 is held."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


root = Path(sys.argv[1]).resolve()
candidate = root / "sdpo_full_50_50_50_20.py"
assert subprocess.check_output(["squeue", "-h", "-j", "668901", "-o", "%T"], text=True).strip() == "PENDING"
job = subprocess.check_output(["scontrol", "show", "job", "668901"], text=True)
assert "Reason=JobHeldUser" in job
assert not (root / "started.json").exists()
assert not (root / "sdpo").exists()
spec = importlib.util.spec_from_file_location("candidate_driver", candidate)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
plan = driver.read(root / "preflight_passed.json")
assert driver.digest(root / "launch.py") == plan["driver_sha256"]
assert driver.digest(root / "source_snapshot.json") == plan["snapshot_sha256"]


def differences(before, after, prefix=""):
    if isinstance(before, dict) and isinstance(after, dict):
        result = set()
        for key in before.keys() | after.keys():
            name = prefix + "." + key if prefix else key
            result |= differences(before.get(key), after.get(key), name)
        return result
    return {prefix} if before != after else set()


updates = {}
for stage, steps in driver.STEPS.items():
    old_command = driver.read(root / "audit" / (stage + "_train_command.json"))
    new_command = driver.command(root, stage, Path(plan["stages"][stage]["initial_model"]))
    assert old_command[:5] == new_command[:5]
    before = dict(item.split("=", 1) for item in old_command[5:])
    after = dict(item.split("=", 1) for item in new_command[5:])
    allowed = {"trainer.save_freq", "+trainer.warmup_checkpoint_steps", "trainer.max_actor_ckpt_to_keep"} if stage == "math" else set()
    assert differences(before, after) == allowed
    with initialize_config_dir(version_base=None, config_dir=str(root / "source/verl/trainer/config")):
        config = compose(config_name="sdpo", overrides=new_command[5:])
    resolved = OmegaConf.to_container(config, resolve=True)
    old_config = OmegaConf.to_container(OmegaConf.load(root / "audit" / (stage + "_config.yaml")), resolve=True)
    expected = {"trainer.save_freq", "trainer.warmup_checkpoint_steps", "trainer.max_actor_ckpt_to_keep"} if stage == "math" else set()
    assert differences(old_config, resolved) == expected
    saves = [10, 20, 30, 40, 50] if stage == "math" else [steps]
    assert list(config.trainer.warmup_checkpoint_steps) == saves
    assert config.trainer.save_freq == (10 if stage == "math" else steps)
    assert config.trainer.max_actor_ckpt_to_keep == len(saves)
    assert not config.trainer.get("remove_previous_ckpt_in_save", False)
    tree = ast.parse((root / "source/experiments/continual/warmup_ab_train.py").read_text())
    callback = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "save_selected")
    saved = []
    scope = dict(selected=set(saves), original=lambda trainer: saved.append(trainer.global_steps))
    exec(compile(ast.Module(body=[callback], type_ignores=[]), "<actual-checkpoint-callback>", "exec"), scope)
    trainer = type("Trainer", (), {})()
    for step in range(1, steps + 1):
        trainer.global_steps = step
        if step == steps or step % config.trainer.save_freq == 0:
            scope["save_selected"](trainer)
    assert saved == saves, (stage, saved)
    updates[stage] = (new_command, OmegaConf.to_yaml(config, resolve=True))
    print("VERIFIED", stage, "save steps", saved, "retain", config.trainer.max_actor_ckpt_to_keep, flush=True)

backup = root / "audit_before_math_checkpoints"
backup.mkdir(exist_ok=False)
shutil.copy2(root / "launch.py", backup / "launch.py")
shutil.copy2(root / "preflight_passed.json", backup / "preflight_passed.json")
shutil.copytree(root / "audit", backup / "audit")
for stage, (command, yaml) in updates.items():
    driver.write(root / "audit" / (stage + "_train_command.json"), command)
    (root / "audit" / (stage + "_config.yaml")).write_text(yaml)
plan["driver_sha256"] = driver.digest(candidate)
driver.write(root / "preflight_passed.json", plan)
os.replace(candidate, root / "launch.py")
driver.write(root / "checkpoint_update.json", dict(
    job_id="668901", math_save_steps=[10, 20, 30, 40, 50], math_max_actor_ckpt_to_keep=5,
    validation="Resolved config diff restricted to three Math checkpoint fields; actual checkpoint callback exercised for all stages",
    driver_sha256=plan["driver_sha256"], backup=str(backup)))
print("INSTALLED: Math 10/20/30/40/50, retain all five; remaining stages unchanged", flush=True)
