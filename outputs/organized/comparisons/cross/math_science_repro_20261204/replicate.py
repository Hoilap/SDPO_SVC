"""Repeat the two matched Science50 arms with an independent training seed."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "math_science_cross_20261129"
sys.path.insert(0, str(ORIGINAL))
from launch import COUNTS, SST, evaluate, read, run_command, sha, validate_model, write
from compare import evaluation


ARMS = ("sst-grpo", "sst-sdpo")
SEED = 43


def prepare():
    import numpy as np
    import pyarrow.parquet as pq
    import yaml

    inputs = read(ORIGINAL / "inputs.json")
    source_manifest = SST / "source_snapshot.json"
    original = [read(ORIGINAL / arm / "preflight.json") for arm in ARMS]
    for plan in original:
        assert sha(source_manifest) == plan["snapshot_sha256"]
        for filename, digest in plan["code_hashes"].items():
            assert sha(Path(filename)) == digest, filename
    for name, digest in read(source_manifest)["source_sha256"].items():
        assert sha(Path(original[0]["source"]) / name) == digest, name
    assert original[0]["initial"] == original[1]["initial"]
    validate_model(Path(original[0]["initial"]))

    reference = read(SST / "reference_study.json")
    for name in inputs["train"] + inputs["tests"]:
        stat = Path(name).stat()
        assert dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) == reference["input_file_stats"][name], name
    total = sum(pq.read_metadata(name).num_rows for name in inputs["train"])
    indices = np.random.default_rng(SEED).choice(total, size=3000, replace=False)
    selection_hash = hashlib.sha256(json.dumps(indices.tolist()).encode()).hexdigest()
    assert selection_hash != inputs["indices_sha256"]

    resolved = []
    for plan in original:
        arm = plan["arm"]
        dest = ROOT / arm
        dest.mkdir(exist_ok=True)
        command = [item.replace(str(ORIGINAL / arm), str(dest)) for item in plan["train"]]
        overrides = dict(item.split("=", 1) for item in command[5:])
        for key in ("data.seed", "actor_rollout_ref.actor.data_loader_seed",
                    "actor_rollout_ref.actor.fsdp_config.seed", "actor_rollout_ref.ref.fsdp_config.seed"):
            overrides[key] = str(SEED)
        overrides.update({
            "trainer.group_name": ROOT.name,
            "trainer.save_freq": "25",
            "+trainer.warmup_checkpoint_steps": "[25,50]",
            "trainer.max_actor_ckpt_to_keep": "2",
        })
        command = [*command[:5], *(f"{key}={value}" for key, value in overrides.items())]
        result = run_command([*command, "--cfg", "job", "--resolve"], arm, capture_output=True, text=True)
        (dest / "science_config.yaml").write_text(result.stdout)
        config = yaml.safe_load(result.stdout)
        actor = config["actor_rollout_ref"]["actor"]
        trainer = config["trainer"]
        assert config["data"]["seed"] == actor["data_loader_seed"] == actor["fsdp_config"]["seed"] == SEED
        assert config["data"]["train_files"] == inputs["train"] and config["data"]["val_files"] == inputs["tests"]
        assert trainer["resume_mode"] == "disable" and trainer["total_training_steps"] == 50
        assert trainer["warmup_checkpoint_steps"] == [25, 50]
        assert actor["policy_loss"]["loss_mode"] == ("vanilla" if arm == "sst-grpo" else "sdpo")
        resolved.append(config)

        final = dest / "hf_models/02-science-raw"
        eval_command = [item.replace(str(ORIGINAL / arm), str(dest)) for item in plan["evaluation"]]
        assert eval_command[eval_command.index("--model") + 1] == str(final)
        probe = eval_command.copy()
        probe[probe.index("--model") + 1] = plan["initial"]
        probe[probe.index("--output-root") + 1] = str(dest / "eval_preflight")
        run_command([*probe, "--preflight-only"], arm)
        write(dest / "plan.json", dict(
            arm=arm, seed=SEED, math_job=plan["math_job"], initial=plan["initial"],
            train=command, evaluation=eval_command, final=str(final), selection_sha256=selection_hash,
            actor=str(dest / "checkpoints/science/global_step_50/actor"),
            code_hashes={**plan["code_hashes"], str(Path(__file__).resolve()): sha(Path(__file__))},
        ))

    for config in resolved:
        config["actor_rollout_ref"]["actor"]["policy_loss"].pop("loss_mode")
        for key in ("default_local_dir", "experiment_name"):
            config["trainer"].pop(key)
    assert resolved[0] == resolved[1], "Unexpected config difference between arms"
    write(ROOT / "preflight.json", dict(seed=SEED, selection_sha256=selection_hash,
                                        available_train=total, selected_train=len(indices), questions=COUNTS))


def run(arm):
    assert (ROOT / "preflight.json").is_file()
    dest = ROOT / arm
    plan = read(dest / "plan.json")
    for name, digest in plan["code_hashes"].items():
        assert sha(Path(name)) == digest, name
    job = os.environ["SLURM_JOB_ID"]
    print(f"START SCIENCE REPLICATION {arm}, seed {SEED}, job {job}", flush=True)
    run_command(plan["train"], arm)
    actor = Path(plan["actor"])
    assert len(list(actor.glob("model_world_size_4_rank_*.pt"))) == 4
    run_command([sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                 "--local_dir", str(actor), "--target_dir", plan["final"]], arm)
    validate_model(Path(plan["final"]))
    metrics = evaluate(plan["evaluation"], dest, "science50")
    write(dest / "complete.json", dict(job_id=job, model=plan["final"], metrics=metrics))
    print(f"FULL EVALUATION VERIFIED {arm}, {metrics}", flush=True)


def report():
    baseline_path = ORIGINAL / "sst-sdpo/math50/math50/0.metrics.json"
    baseline = evaluation(baseline_path)
    rows = []
    for seed in (42, SEED):
        for arm in ARMS:
            dest = (ORIGINAL if seed == 42 else ROOT) / arm
            complete = read(dest / "complete.json")
            metrics = Path(complete.get("metrics", dest / "science50/science50/0.metrics.json"))
            values = evaluation(metrics)
            rows.append(dict(seed=seed, arm=arm, job_id=complete["job_id"],
                             **{f"after_{key}": value for key, value in values.items()},
                             **{f"change_{key}_pp": value - baseline[key] for key, value in values.items()}))
    with (ROOT / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    contrasts = []
    for grpo, sdpo in zip(rows[::2], rows[1::2]):
        assert grpo["seed"] == sdpo["seed"]
        contrasts.append(dict(seed=grpo["seed"], **{
            f"grpo_minus_sdpo_{key}_pp": grpo[f"after_{key}"] - sdpo[f"after_{key}"] for key in baseline
        }))
    write(ROOT / "contrasts.json", dict(baseline=str(baseline_path), contrasts=contrasts))
    print(json.dumps(contrasts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run", "report"))
    parser.add_argument("arm", nargs="?", choices=ARMS)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    elif args.phase == "run":
        if args.arm is None:
            parser.error("run requires an arm")
        run(args.arm)
    else:
        report()
