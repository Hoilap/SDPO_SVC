"""Measure the GRPO Science export against its Math 50 parent."""

import ast
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = Path("/share/home/dengkn/SDPO_SVC")
PARENT = REPO / "outputs/grpo_math50_ref589465_592879/study-20261115-lr1e6-relaunch668488"
MATH = PARENT / "grpo/hf_models/01-math-raw"
PREVIOUS = REPO / "outputs/grpo_668499_science_geometry_20261122"
REFERENCE = REPO / "outputs/math_575705_geometry_20261117"
STUDY = REPO / "outputs/grpo_tail668499/study-20261115-s50-t50-c20"
SCIENCE = STUDY / "grpo/hf_models/02-science-raw"
RANK = 64
PARTS = 16


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shard_index(model, suffixes):
    index = read(model / "model.safetensors.index.json")["weight_map"]
    shapes = {}
    for shard in sorted(set(index.values())):
        with (model / shard).open("rb") as stream:
            header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
        for name, spec in header.items():
            if name.endswith(suffixes):
                assert index[name] == shard
                shapes[name] = spec["shape"]
    assert set(shapes) == {key for key in index if key.endswith(suffixes)}
    return shapes, sorted(set(index.values()))


def prepare():
    source = ast.parse((REPO / "verl/model_merger/svc.py").read_text())
    suffixes, = (
        ast.literal_eval(node.value) for node in source.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "DEFAULT_WEIGHT_SUFFIXES" for target in node.targets)
    )

    submission = read(STUDY / "submission.json")
    boundary = read(STUDY / "grpo/science_model_complete.json")
    parent = Path(submission["parent"])
    math_model = parent / "grpo/hf_models/01-math-raw"
    command = (STUDY / "grpo/science_train_command.json").read_text()
    assert submission["job_id"] == "668543" and submission["dependency"] == "afterok:668499"
    assert str(math_model) in command and "total_training_steps=50" in command
    assert parent == PARENT and math_model == MATH
    assert read(parent / "grpo/model_complete.json") == {"model": str(MATH), "step": 50}
    assert boundary == {"model": str(SCIENCE), "steps": 50}
    assert (STUDY / "grpo/checkpoints/science/latest_checkpointed_iteration.txt").read_text().strip() == "50"

    math_shapes, math_shards = shard_index(MATH, suffixes)
    target_shapes, target_shards = shard_index(SCIENCE, suffixes)
    assert math_shapes == target_shapes and len(math_shapes) == 252
    prior_plan = read(PREVIOUS / "manifest.json")
    assert prior_plan["target"] == str(SCIENCE) and prior_plan["math_checkpoint"] == str(MATH)
    assert prior_plan["matrices"] == math_shapes
    prior_hashes = read(PREVIOUS / "verified_shards.json")["target"]
    assert sorted(prior_hashes) == target_shards
    decomposition_hash = digest(REFERENCE / "measure_weight_geometry.py")
    assert decomposition_hash == prior_plan["decomposition_sha256"]

    write(ROOT / "manifest.json", dict(
        math_job=668499, math_step=50, math_checkpoint=str(math_model),
        science_job=668543, science_step=50, checkpoint_type="raw",
        base=str(MATH), target=str(SCIENCE), cache=None,
        base_shards=math_shards, expected_target_shards=prior_hashes,
        decomposition_sha256=decomposition_hash,
        rank=RANK, parts=PARTS, matrices=math_shapes,
    ))


def compute(part, plan):
    if part == PARTS:
        target_hashes = {name: digest(SCIENCE / name) for name in plan["expected_target_shards"]}
        assert target_hashes == plan["expected_target_shards"]
        write(ROOT / "verified_shards.json", dict(
            base={name: digest(MATH / name) for name in plan["base_shards"]}, target=target_hashes,
        ))
        return

    import torch

    from measure_delta_spectrum import spectrum_metrics
    from measure_weight_geometry import compare, decompose
    from verl.model_merger.svc import TensorSource

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    base = TensorSource(MATH)
    target = TensorSource(SCIENCE)
    path = ROOT / f"part_{part:02d}.jsonl"
    temporary = path.with_suffix(".tmp")
    with torch.no_grad(), temporary.open("w") as stream:
        for name in list(plan["matrices"])[part::PARTS]:
            initial, final = base.get_tensor(name), target.get_tensor(name)
            shape = plan["matrices"][name]
            assert list(initial.shape) == list(final.shape) == shape
            initial_s, initial_u, initial_gap = decompose(initial, RANK)
            final_s, final_u, final_gap = decompose(final, RANK)
            assert min(initial_gap, final_gap) > 0, name
            geometry = compare(initial_s, initial_u, final_s, final_u)

            delta = final.float() - initial.float()
            svd = spectrum_metrics(delta)
            direct = torch.linalg.vector_norm(delta.double()).item()
            assert math.isclose(svd["delta_norm"], direct, rel_tol=1e-5, abs_tol=1e-12), name
            assert svd["rank_slots"] == min(shape) and svd["tail_slots"] == min(shape) // 2
            top = math.fsum(value ** 2 for value in svd["singular_values"][:math.ceil(min(shape) / 100)])
            row = dict(matrix=name, shape=shape, base_gap=initial_gap, target_gap=final_gap,
                       delta_energy=svd["delta_norm"] ** 2, bottom50_energy=svd["tail_norm"] ** 2,
                       top1_energy=top, **geometry)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(name, flush=True)
    temporary.replace(path)


def collect(plan):
    hashes = read(ROOT / "verified_shards.json")
    assert sorted(hashes["base"]) == plan["base_shards"]
    assert hashes["target"] == plan["expected_target_shards"]
    rows = []
    for part in range(PARTS):
        records = [json.loads(line) for line in (ROOT / f"part_{part:02d}.jsonl").read_text().splitlines()]
        assert [row["matrix"] for row in records] == list(plan["matrices"])[part::PARTS]
        rows.extend(records)
    rows.sort(key=lambda row: row["matrix"])
    assert len(rows) == len({row["matrix"] for row in rows}) == len(plan["matrices"])
    assert all(0 <= row["bottom50_energy"] + row["top1_energy"] <= row["delta_energy"] for row in rows)
    total = math.fsum(row["delta_energy"] for row in rows)
    bottom = math.fsum(row["bottom50_energy"] for row in rows)
    top = math.fsum(row["top1_energy"] for row in rows)
    largest = max(rows, key=lambda row: row["max_principal_angle_deg"])
    metrics = dict(
        bottom50_frobenius_norm=math.sqrt(bottom),
        E_bottom50_pct=100 * bottom / total if total else 0,
        top1_frobenius_norm=math.sqrt(top),
        E_top1_pct=100 * top / total if total else 0,
        pooled_nss=math.sqrt(math.fsum(row["spectral_change_sq"] for row in rows) /
                             math.fsum(row["base_energy"] for row in rows)),
        mean_matrix_nss=math.fsum(row["nss"] for row in rows) / len(rows),
        mean_max_principal_angle_deg=math.fsum(row["max_principal_angle_deg"] for row in rows) / len(rows),
        global_max_principal_angle_deg=largest["max_principal_angle_deg"],
    )
    write(ROOT / "metrics.json", dict(
        metrics=metrics, matrix_count=len(rows), rank=plan["rank"],
        largest_angle_matrix=largest["matrix"], base_cache=plan["cache"], cache_hits=0,
        base=plan["base"], target=plan["target"], total_delta_energy=total,
    ))
    for name, records in (("metrics.csv", [metrics]), ("matrices.csv", rows)):
        with (ROOT / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "prepare":
        prepare()
    elif command == "collect":
        collect(read(ROOT / "manifest.json"))
    else:
        compute(int(command), read(ROOT / "manifest.json"))
