"""Measure the final Science export against the base and its Math parent."""

import argparse
import hashlib
import json
from pathlib import Path


REPO = Path("/share/home/dengkn/SDPO_SVC")
STUDY = REPO / "outputs/two_sdpo_experiments/study-20261116-m10s10-m50s50"
ARM = STUDY / "m50-s50"
BASE = REPO.parent / "model/Qwen3-4B-Instruct-2507"
CACHE = REPO / "outputs/weight_geometry_cache/Qwen3-4B-Instruct-2507-r64-fp64"
REFERENCE = REPO / "outputs/math_575705_geometry_20261117"
MATH = ARM / "hf_models/01-math"
SCIENCE = ARM / "hf_models/02-science"
ROOT = Path(__file__).resolve().parent
SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
RANK = 64
PARTS = 16


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def storage_types(model, names):
    weights = read(model / "model.safetensors.index.json")["weight_map"]
    assert {k for k in weights if k.endswith(tuple(f".{s}.weight" for s in SUFFIXES))} == set(names)
    for shard in set(weights[k] for k in names):
        with (model / shard).open("rb") as stream:
            header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
        assert all(header[k]["dtype"] == "F32" for k in names if weights[k] == shard)


def manifest():
    assert read(ARM / "complete.json") == {"job_id": "668980", "final_model": str(SCIENCE)}
    assert read(ARM / "science_complete.json") == {"steps": 50, "final_model": str(SCIENCE)}
    assert read(ARM / "math_complete.json") == {"steps": 50, "final_model": str(MATH)}
    tail = STUDY / "tail-668980-t50-c20"
    assert read(tail / "complete.json")["job_id"] == "673964"
    assert read(tail / "preflight_passed_16cpu.json")["stages"]["tool"]["initial_model"] == str(SCIENCE)

    cache = read(CACHE / "manifest.json")
    names = cache["matrices"]
    assert len(names) == len(set(names)) == 252
    assert cache["base"] == str(BASE.resolve()) and cache["rank"] == RANK
    assert cache["dtype"] == "float64" and cache["method"] == "smaller_gram_eigh_qr"
    assert cache["decomposition_sha256"] == digest(REFERENCE / "measure_weight_geometry.py")
    assert all((CACHE / f"{name}.pt").is_file() for name in names)
    for model in (MATH, SCIENCE):
        storage_types(model, names)
    return dict(parent_job=668980, analysis_target_job=673964, step=50, rank=RANK, parts=PARTS,
                base=str(BASE), math=str(MATH), science=str(SCIENCE), matrices=names,
                cache=str(CACHE), cache_shard_sha256=cache["shards"],
                method="fp64_smaller_gram_eigh", comparison="top-64 left singular subspaces and full-spectrum NSS")


def compute(part, plan):
    if part == PARTS:
        assert {name: digest(BASE / name) for name in plan["cache_shard_sha256"]} == plan["cache_shard_sha256"]
        (ROOT / "base_cache_verified.json").write_text(json.dumps(plan["cache_shard_sha256"], indent=2) + "\n")
        print("Base checkpoint shard hashes match the FP64 cache manifest", flush=True)
        return

    import torch
    from measure_weight_geometry import compare, decompose
    from verl.model_merger.svc import TensorSource

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    math_model, science_model = TensorSource(MATH), TensorSource(SCIENCE)
    names = plan["matrices"][part::PARTS]
    path = ROOT / f"part_{part:02d}.jsonl"
    existing = [json.loads(line)["matrix"] for line in path.read_text().splitlines()] if path.exists() else []
    assert existing == names[:len(existing)]
    with torch.no_grad(), path.open("a") as stream:
        for name in names[len(existing):]:
            cached = torch.load(CACHE / f"{name}.pt", map_location="cpu", weights_only=True)
            math = math_model.get_tensor(name)
            science = science_model.get_tensor(name)
            assert cached["matrix"] == name and cached["shape"] == list(math.shape) == list(science.shape)
            assert math.dtype == science.dtype == torch.float32
            assert cached["basis"].dtype == cached["singular"].dtype == torch.float64
            base_s, base_u = cached["singular"], cached["basis"]
            assert base_u.shape == (math.shape[0], RANK) and base_s.shape == (min(math.shape),)
            math_s, math_u, math_gap = decompose(math, RANK)
            science_s, science_u, science_gap = decompose(science, RANK)
            record = dict(matrix=name, shape=cached["shape"], science_relative_gap_at_r=science_gap,
                          math_relative_gap_at_r=math_gap, base_relative_gap_at_r=cached["gap"],
                          base_to_math=compare(base_s, base_u, math_s, math_u),
                          base_to_science=compare(base_s, base_u, science_s, science_u),
                          math_to_science=compare(math_s, math_u, science_s, science_u))
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            print(f"part={part} {name} angle={record['base_to_science']['max_principal_angle_deg']:.6g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", nargs="?", type=int, choices=range(PARTS + 1))
    args = parser.parse_args()
    if args.part is None:
        plan = manifest()
        (ROOT / "manifest.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(f"Verified the Math and Science FP32 exports and all {len(plan['matrices'])} cached matrices")
    else:
        compute(args.part, read(ROOT / "manifest.json"))
