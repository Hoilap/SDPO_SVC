"""Compare the Science updates and measure Math drift for RLCSD job 737688."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import sys


OUT = Path(__file__).resolve().parent
REPO = OUT.parent.parent
LAUNCH = REPO / "outputs/rlcsd_cl_lr1e6/launch-8837c5b.VR4OILh8"
RUN = LAUNCH / "run"
BASE = REPO.parent / "model/Qwen3-4B-Instruct-2507"
CACHE = REPO / "outputs/weight_geometry_cache/Qwen3-4B-Instruct-2507-r64-fp64"
PATHS = {
    "base": BASE,
    "math50": RUN / "hf_models/01-math-raw",
    "science10": RUN / "checkpoints/RLCSD-CL-02-science/global_step_10",
    "science50": RUN / "hf_models/02-science-raw",
}
RANK = 64
PARTS = 24
SUFFIXES = tuple(f".{projection}_proj.weight" for projection in ("q", "k", "v", "o", "gate", "up", "down"))

sys.path[:0] = [str(REPO / "outputs" / name) for name in (
    "math_575705_geometry_20261117", "../science10/science10_direction_similarity_20261202",
)]


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def inputs():
    from verl.model_merger.svc import DEFAULT_WEIGHT_SUFFIXES, TensorSource

    sources = {label: TensorSource(path) for label, path in PATHS.items()}
    sets = [{name for name in source.keys if name.endswith(DEFAULT_WEIGHT_SUFFIXES)}
            for source in sources.values()]
    if len(sets[0]) != 252 or any(names != sets[0] for names in sets):
        raise ValueError("Expected the same 252 projection matrices in all four models")
    return sources, sorted(sets[0], key=lambda name: (int(name.split('.')[2]), name))


def storage(model, shards, names):
    records = {}
    for shard in sorted(shards):
        with (model / shard).open("rb") as stream:
            header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
        records.update({name: header[name] for name in names if name in header})
    if set(records) != set(names):
        raise ValueError(f"Missing projection weight in {model}")
    return records


def command(stage):
    path = RUN / "audit" / stage / "train_command.sh"
    return dict(word.split("=", 1) for word in shlex.split(path.read_text()) if "=" in word)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def preflight():
    if (LAUNCH / "job-id.txt").read_text().strip() != "737688":
        raise ValueError("Incorrect training job")
    math_cmd = command("RLCSD-CL-01-math")
    science_cmd = command("RLCSD-CL-02-science")
    for train, start, end in ((math_cmd, "base", "math50"), (science_cmd, "math50", "science50")):
        if (train["actor_rollout_ref.model.path"] != str(PATHS[start])
                or train["+trainer.final_hf_model_dir"] != str(PATHS[end])
                or train["trainer.total_training_steps"] != "50"):
            raise ValueError(f"Unexpected training lineage for {end}")
    if (science_cmd["+trainer.hf_checkpoint_steps"] != "[10]"
            or Path(science_cmd["trainer.default_local_dir"]) / "global_step_10" != PATHS["science10"]):
        raise ValueError("Unexpected Science 10 checkpoint")

    index_paths = {label: path / "model.safetensors.index.json" for label, path in PATHS.items()}
    weight_maps = {label: read(path)["weight_map"] for label, path in index_paths.items()}
    projections = [{name for name in mapping if name.endswith(SUFFIXES)} for mapping in weight_maps.values()]
    if len(projections[0]) != 252 or any(names != projections[0] for names in projections):
        raise ValueError("Expected the same 252 projection matrices in all four models")
    names = sorted(projections[0], key=lambda name: (int(name.split('.')[2]), name))
    shards = {label: sorted(set(mapping.values())) for label, mapping in weight_maps.items()}
    headers = {label: storage(path, shards[label], names) for label, path in PATHS.items()}
    precision = {label: dict(Counter(item["dtype"] for item in records.values()))
                 for label, records in headers.items()}
    if any(precision[label] != {"F32": 252} for label in PATHS if label != "base"):
        raise ValueError(f"Unexpected export precision: {precision}")
    if any(headers[label][name]["shape"] != headers["base"][name]["shape"]
           for label in PATHS for name in names):
        raise ValueError("Checkpoint matrix shapes differ")
    print("Verified checkpoint lineage, precision and matrix shapes. Checking base cache hashes.", flush=True)

    cache_path = None
    cache_error = None
    try:
        if not (CACHE / "manifest.json").is_file():
            raise ValueError("Base cache manifest missing")
        expected = dict(format_version=1, base=str(BASE.resolve()), rank=RANK, dtype="float64",
                        method="smaller_gram_eigh_qr", matrices=sorted(names),
                        decomposition_sha256=digest(REPO / "outputs/math_575705_geometry_20261117/measure_weight_geometry.py"),
                        shards={shard: digest(BASE / shard) for shard in shards["base"]})
        if read(CACHE / "manifest.json") != expected:
            raise ValueError("Base cache identity mismatch")
        cache_path = str(CACHE)
    except ValueError as exc:
        cache_error = str(exc)
    write(OUT / "inputs.json", {
        "training_job": 737688, "checkpoints": {label: str(path) for label, path in PATHS.items()},
        "steps": {"base": 0, "math50": 50, "science10": 10, "science50": 50},
        "storage": precision, "matrix_names": names, "parts": PARTS, "rank": RANK,
        "index_sha256": {label: digest(path) for label, path in index_paths.items()},
        "base_cache": cache_path, "base_cache_error": cache_error,
    })
    print(f"Verified {len(names)} projection matrices. Base cache: {cache_path or cache_error}.", flush=True)


def base_geometry(cache_dir, name, weight):
    import torch
    from measure_weight_geometry import decompose

    path = Path(cache_dir) / f"{name}.pt" if cache_dir else None
    if path is None or not path.is_file():
        return (*decompose(weight, RANK), False)
    row = torch.load(path, map_location="cpu", weights_only=True)
    singular, basis = row["singular"], row["basis"]
    if (row["matrix"] != name or row["shape"] != list(weight.shape)
            or singular.shape != (min(weight.shape),) or basis.shape != (weight.shape[0], RANK)
            or singular.dtype != torch.float64 or basis.dtype != torch.float64
            or not torch.isfinite(singular).all() or not torch.isfinite(basis).all()):
        raise ValueError(f"Invalid cached decomposition: {name}")
    return singular, basis, row["gap"], True


def math_metrics(name, base, math50, cache_dir):
    import torch
    from measure_delta_spectrum import spectrum_metrics
    from measure_weight_geometry import compare, decompose

    delta = math50 - base
    spectrum = spectrum_metrics(delta)
    direct = torch.linalg.vector_norm(delta.double()).item()
    if not math.isclose(direct, spectrum["delta_norm"], rel_tol=1e-5, abs_tol=1e-12):
        raise ValueError(f"Delta spectrum energy mismatch: {name}")
    singular, basis, gap, hit = base_geometry(cache_dir, name, base)
    target_singular, target_basis, target_gap = decompose(math50, RANK)
    geometry = compare(singular, basis, target_singular, target_basis)
    return {"spectrum": spectrum, "geometry": geometry, "base_gap": gap, "target_gap": target_gap,
            "cache_hit": hit}


def science_metrics(math50, early, late):
    import numpy as np
    from measure_parallel import compare, dominant, energy

    a = early.double().numpy()
    b = late.double().numpy()
    origin = math50.double().numpy()
    raw = {"inner": float(np.einsum("ij,ij->", a, b)), "early_energy": energy(a), "late_energy": energy(b)}
    raw["cosine"] = raw["inner"] / math.sqrt(raw["early_energy"] * raw["late_energy"])
    a -= origin
    b -= origin
    return {"weight": raw, "update": compare(a, b, dominant(a), dominant(b))}


def worker(part):
    import torch

    torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    torch.set_num_interop_threads(1)
    manifest = read(OUT / "inputs.json")
    sources, names = inputs()
    if names != manifest["matrix_names"] or PARTS != manifest["parts"]:
        raise ValueError("Projection list changed since preflight")
    selected = names[part::PARTS]
    path = OUT / "parts" / f"{part}.jsonl"
    done = {json.loads(line)["matrix"] for line in path.read_text().splitlines()} if path.exists() else set()
    if not done <= set(selected):
        raise ValueError(f"Unexpected completed matrices in part {part}")
    with torch.no_grad(), path.open("a") as stream:
        for name in selected:
            if name in done:
                continue
            weights = {label: source.get_tensor(name).float() for label, source in sources.items()}
            if len({tuple(weight.shape) for weight in weights.values()}) != 1:
                raise ValueError(f"Matrix shapes differ: {name}")
            math_result = math_metrics(name, weights["base"], weights["math50"], manifest["base_cache"])
            science_result = science_metrics(weights["math50"], weights["science10"], weights["science50"])
            stream.write(json.dumps({"matrix": name, "math": math_result, "science": science_result},
                                    allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
            print(f"Completed part {part}: {name}", flush=True)


def pooled_cosine(rows, inner, first_energy, second_energy):
    return math.fsum(row[inner] for row in rows) / math.sqrt(
        math.fsum(row[first_energy] for row in rows) * math.fsum(row[second_energy] for row in rows)
    )


def finalize():
    from summarize_checkpoint_svd import summarize_rows

    manifest = read(OUT / "inputs.json")
    rows = {}
    for part in range(PARTS):
        selected = manifest["matrix_names"][part::PARTS]
        records = [json.loads(line) for line in (OUT / "parts" / f"{part}.jsonl").read_text().splitlines()]
        if [row["matrix"] for row in records] != selected:
            raise ValueError(f"Missing, duplicate or reordered records in part {part}")
        rows.update((row["matrix"], row) for row in records)

    spectra = {name: row["math"]["spectrum"] for name, row in rows.items()}
    geometry = {name: row["math"]["geometry"] for name, row in rows.items()}
    drift = summarize_rows(spectra, geometry)
    drift["mean_matrix_nss"] = math.fsum(row["nss"] for row in geometry.values()) / len(rows)
    drift["largest_angle_matrix"] = max(geometry, key=lambda n: geometry[n]["max_principal_angle_deg"])
    drift["base_cache_hits"] = sum(row["math"]["cache_hit"] for row in rows.values())
    updates = [row["science"]["update"] for row in rows.values()]
    weights = [row["science"]["weight"] for row in rows.values()]

    def mean(records, key):
        return math.fsum(row[key] for row in records) / len(records)

    similarity = {
        "matrix_count": len(rows),
        "weight_cosine_pooled": pooled_cosine(weights, "inner", "early_energy", "late_energy"),
        "weight_cosine_mean": mean(weights, "cosine"),
        "update_cosine_pooled": pooled_cosine(updates, "inner", "src_energy", "ref_energy"),
        "update_cosine_mean": mean(updates, "cosine"),
        "science10_update_norm": math.sqrt(math.fsum(row["src_energy"] for row in updates)),
        "science50_update_norm": math.sqrt(math.fsum(row["ref_energy"] for row in updates)),
        "top_rank_update_cosine": {
            str(rank): {"pooled": pooled_cosine(updates, f"top_inner_{rank}", f"src_top_energy_{rank}",
                                               f"ref_top_energy_{rank}"),
                        "mean": mean(updates, f"top_cosine_{rank}")}
            for rank in (1, 8, 32, 64)
        },
    }
    summary = {"inputs": manifest, "science_similarity": similarity, "math_drift": drift}
    write(OUT / "summary.json", summary)
    print(json.dumps({"science_similarity": similarity, "math_drift": drift}, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "worker", "finalize"))
    parser.add_argument("--part", type=int, choices=range(PARTS))
    args = parser.parse_args()
    if args.action == "preflight":
        preflight()
    elif args.action == "finalize":
        finalize()
    else:
        if args.part is None:
            parser.error("worker requires --part")
        worker(args.part)


if __name__ == "__main__":
    main()
