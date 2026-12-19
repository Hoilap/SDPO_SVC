"""Validate and attach a dedicated Code evaluation job to a pending curriculum."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2) + "\n").encode()


def run(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def replace_file(path, value):
    temporary = path.with_name("." + path.name + ".code-eval-update")
    temporary.write_bytes(value)
    temporary.replace(path)


def revised_invocation(path, gpus, cpus, workers):
    changes = {
        "ray_kwargs.ray_init.num_cpus=16": f"ray_kwargs.ray_init.num_cpus={cpus}",
        "trainer.n_gpus_per_node=4": f"trainer.n_gpus_per_node={gpus}",
        "actor_rollout_ref.rollout.agent.num_workers=2": f"actor_rollout_ref.rollout.agent.num_workers={gpus // 2}",
        "++trainer.validation_reward_num_workers=2": f"++trainer.validation_reward_num_workers={workers}",
    }
    before = read(path)
    assert set(changes) <= set(before)
    assert {
        "++trainer.validation_pipeline=True", "reward_model.enable=False", "reward_model.use_reward_loop=False",
    } <= set(before)
    return [changes.get(item, item) for item in before]


def preflight(root, staging, resources):
    source = root / "source"
    launch = (staging / "launch.py").read_bytes()
    compile(launch, str(staging / "launch.py"), "exec")
    plan_path = root / "preflight_passed.json"
    plan = read(plan_path)
    assert plan["launcher_sha256"] == digest((root / "launch.py").read_bytes())
    assert plan["snapshot_sha256"] == digest((root / "source_snapshot.json").read_bytes())
    assert not (root / "code_eval_submission.json").exists()
    plan["launcher_sha256"] = digest(launch)
    changes = {root / "launch.py": launch, plan_path: encode(plan)}
    env = dict(os.environ, TASK="evaluation", EXPERIMENT="sdpo-absadv-code-eval",
               PYTHONPATH=str(source), TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    for group, details in plan["stages"]["code"]["evaluation"].items():
        invocation = root / "audit/evaluation/code" / group / "full_test/invocation.json"
        workers = resources["workers"] if group == "other" else 2
        cmd = revised_invocation(invocation, resources["gpus"], resources["cpus"], workers)
        assert "data.val_files=" + json.dumps(details["files"]) in cmd
        command = [sys.executable, *cmd[1:], "--cfg", "job", "--resolve"]
        subprocess.run(command, cwd=source, env=env, stdout=subprocess.DEVNULL, check=True)
        changes[invocation] = encode(cmd)
        print(f"CODE {group} HYDRA VERIFIED: {resources['gpus']} GPUs, {resources['cpus']} Ray CPUs, {workers} scorers",
              flush=True)
    return changes


def attach(root, staging, resources, changes):
    training_job = (root / "submission_job_id.txt").read_text().strip()
    assert training_job == "705318"
    assert run("squeue", "-h", "-j", training_job, "-o", "%T") == "PENDING"
    assert not (root / "sdpo/started.json").exists()
    assert not run("squeue", "-h", "-u", os.environ["USER"], "-n", "sdpo-absadv-code-eval", "-o", "%i")
    backups = {path: path.read_bytes() for path in changes}
    assert digest(backups[root / "launch.py"]) == json.loads(backups[root / "preflight_passed.json"])["launcher_sha256"]
    run("scontrol", "hold", training_job)
    child = None
    submission = root / "code_eval_submission.json"
    committed = False
    try:
        pending = run("squeue", "-h", "-j", training_job, "-o", "%T %r")
        assert pending == "PENDING JobHeldUser", pending
        assert not (root / "sdpo/started.json").exists()
        assert all(path.read_bytes() == content for path, content in backups.items())
        assert not submission.exists()
        child = run(
            "sbatch", "--parsable", f"--dependency=afterok:{training_job}", "--kill-on-invalid-dep=yes",
            f"--gpus-per-node={resources['gpus']}", f"--cpus-per-task={resources['cpus']}",
            f"--export=ALL,SDPO_ABSADV_STUDY={root}", f"--output={root}/logs/%j.out",
            f"--error={root}/logs/%j.err", str(staging / "run_code_eval.sbatch"),
        ).split(";")[0]
        assert child.isdecimal(), child
        job = dict(training_job=training_job, evaluation_job=child, resources=resources)
        for path, content in changes.items():
            replace_file(path, content)
        replace_file(submission, encode(job))
        committed = True
        print("CODE_EVAL_SUBMISSION " + json.dumps(job), flush=True)
    finally:
        try:
            if child and child.isdecimal() and not committed:
                for path, content in backups.items():
                    replace_file(path, content)
                run("scancel", child)
        finally:
            run("scontrol", "release", training_job)
    print(run("squeue", "-j", f"{training_job},{child}", "-o", "%.12i %.25j %.10T %.24R %.7C %.12b"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--gpus", type=int, choices=(4, 8), required=True)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    root = args.study_root.resolve()
    staging = Path(__file__).resolve().parent
    resources = {"gpus": 4, "cpus": 48, "workers": 10} if args.gpus == 4 else {
        "gpus": 8, "cpus": 56, "workers": 8,
    }
    changes = preflight(root, staging, resources)
    if args.submit:
        attach(root, staging, resources, changes)


if __name__ == "__main__":
    main()
