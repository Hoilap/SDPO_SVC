"""Measure FP32 actor updates and overlap with Math's singular directions."""

import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

from measure_equal_step_geometry import NumpySource, analyze
from launch import read, write

SUFFIXES = tuple(f"{p}_proj.weight" for p in ("q", "k", "v", "o", "gate", "up", "down"))
LENGTHS = [0.0001, 0.0003, 0.001, 0.003, 0.01]
RANK = 64


def raw_projections(actor):
    import torch
    from torch.distributed.tensor import DTensor

    torch.set_num_threads(1)
    shards = [torch.load(actor / f"model_world_size_4_rank_{rank}.pt", map_location="cpu",
                         weights_only=False) for rank in range(4)]
    tensors = {}
    for name in sorted(shards[0]):
        if not name.endswith(SUFFIXES):
            continue
        values = [shard.pop(name) for shard in shards]
        assert all(isinstance(value, DTensor) for value in values), name
        placements = values[0].placements
        assert len(placements) == 1 and placements[0].is_shard(0), (name, placements)
        parts = [value.to_local() for value in values]
        assert all(part.dtype == torch.float32 for part in parts), name
        tensor = torch.cat(parts)
        assert tensor.shape == values[0].shape
        tensors[name] = tensor.numpy()
    return tensors


def spectrum_record(singular):
    import numpy as np

    energy = np.square(singular, dtype=np.float64)
    total = float(energy.sum())
    if total == 0:
        return dict(energy=0., head=0., tail=0., entropy_rank_fraction=0.)
    p = energy[energy > 0] / total
    count = len(singular)
    return dict(energy=total, head=float(energy[:math.ceil(count / 100)].sum()),
                tail=float(energy[-(count // 2):].sum()),
                entropy_rank_fraction=float(np.exp(-np.sum(p * np.log(p))) / count))


def overlap(math_delta, science_delta):
    import numpy as np
    from scipy.linalg import eigh

    tall = math_delta.shape[0] >= math_delta.shape[1]
    short = math_delta.T @ math_delta if tall else math_delta @ math_delta.T
    size = len(short)
    values, vectors = eigh(short, subset_by_index=(size - RANK - 1, size - 1), driver="evr")
    s = np.sqrt(np.maximum(values[::-1], 0))
    math_energy = float(np.einsum("ij,ij->", math_delta, math_delta))
    k = min(RANK, int(np.searchsorted(np.cumsum(s[:RANK] ** 2), .99 * math_energy)) + 1)
    if s[k-1] <= 0:
        raise ValueError("Math update has no resolvable singular direction")
    short_basis = vectors[:, ::-1][:, :k]
    if tall:
        right = short_basis
        left = np.linalg.qr((math_delta @ right) / s[:k], mode="reduced")[0]
    else:
        left = short_basis
        right = np.linalg.qr((math_delta.T @ left) / s[:k], mode="reduced")[0]
    lproj, rproj = left.T @ science_delta, science_delta @ right
    lenergy = float(np.linalg.norm(lproj)**2)
    renergy = float(np.linalg.norm(rproj)**2)
    joint = float(np.linalg.norm(lproj @ right)**2)
    m, n = math_delta.shape
    isotropic = k / m + k / n - k*k / (m*n)
    return dict(left=lenergy, right=renergy, joint=joint, touched=lenergy + renergy - joint,
                signed_inner=float(np.einsum("ij,ij->", math_delta, science_delta)),
                boundary_gap=float((s[k-1]-s[k])/s[k-1]), focused_rank=k,
                focused_isotropic_fraction=isotropic,
                focused_math_energy_fraction=float(np.sum(s[:k]**2) / math_energy))


def measure(name):
    import numpy as np
    from scipy.linalg import svdvals

    base, _ = BASE.get(name)
    math_saved, math_dtype = MATH.get(name)
    math_raw, raw_dtype = MATH_RAW.get(name)
    science = SCIENCE[name].astype(np.float64)
    assert raw_dtype == "torch.float32" and math_dtype == "torch.bfloat16"
    assert base.shape == math_saved.shape == math_raw.shape == science.shape, name
    math_delta = math_raw - base
    science_delta = science - math_saved
    sd = spectrum_record(svdvals(science_delta.astype(np.float32), check_finite=False))
    md = spectrum_record(svdvals(math_delta.astype(np.float32), check_finite=False))
    math_geometry = analyze(base, math_raw, RANK, [])
    science_geometry = analyze(math_saved, science, RANK, LENGTHS)
    for update, geometry in ((md, math_geometry), (sd, science_geometry)):
        assert math.isclose(update["energy"], geometry["delta_energy"], rel_tol=3e-6), name
    return dict(matrix=name, math_update=md, science_update=sd, math_weight=math_geometry,
                science_weight=science_geometry, math_delta_overlap=overlap(math_delta, science_delta))


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def aggregate(rows, update_name, geometry_name):
    deltas = [r[update_name] for r in rows]
    geometries = [r[geometry_name] for r in rows]
    actual = [r["actual"] for r in geometries]
    energy = math.fsum(r["energy"] for r in deltas)
    head = math.fsum(r["head"] for r in deltas)
    tail = math.fsum(r["tail"] for r in deltas)
    max_angle = max(range(len(rows)), key=lambda index: actual[index]["max_angle_deg"])
    return dict(
        matrix_count=len(rows), delta_frobenius=math.sqrt(energy), bottom50_frobenius=math.sqrt(tail),
        bottom50_energy=tail / energy, top1_frobenius=math.sqrt(head), top1_energy=head / energy,
        normalized_update_energy_entropy_rank_mean=mean(r["entropy_rank_fraction"] for r in deltas),
        pooled_nss=math.sqrt(math.fsum(r["spectral_change_sq"] for r in actual)
                             / math.fsum(r["base_energy"] for r in geometries)),
        mean_nss=mean(r["nss"] for r in actual),
        mean_max_angle_deg=mean(r["max_angle_deg"] for r in actual),
        max_angle_deg=actual[max_angle]["max_angle_deg"], max_angle_matrix=rows[max_angle]["matrix"],
        mean_D64=mean(r["D"] for r in actual), mean_A64=mean(r["A"] for r in actual),
    )


def main(dest):
    global BASE, MATH, MATH_RAW, SCIENCE

    import numpy  # Start BLAS before forking, with threads limited by Slurm.
    from scipy.linalg import eigh, svdvals  # noqa: F401

    plan = read(dest / "preflight.json")
    BASE = NumpySource(plan["base"])
    MATH = NumpySource(plan["initial"])
    MATH_RAW = NumpySource(plan["math_fp32"])
    SCIENCE = raw_projections(Path(plan["actor"]))
    names = sorted(SCIENCE)
    assert len(names) == 252 and set(names) == MATH_RAW.keys and set(names) <= BASE.keys & MATH.keys
    output = dest / "spectra_matrices.json"
    with mp.get_context("fork").Pool(min(12, len(os.sched_getaffinity(0)))) as pool:
        rows = []
        for i, row in enumerate(pool.imap_unordered(measure, names, chunksize=1), 1):
            rows.append(row)
            if i % 36 == 0:
                print("SPECTRA", plan["arm"], f"{i}/252", flush=True)
    rows.sort(key=lambda r: r["matrix"])
    assert len(rows) == 252
    write(output, rows)
    math_metrics = aggregate(rows, "math_update", "math_weight")
    science_metrics = aggregate(rows, "science_update", "science_weight")
    total_sci = science_metrics["delta_frobenius"] ** 2
    blocks = [r["math_delta_overlap"] for r in rows]
    overlaps = {k + "_energy_fraction": math.fsum(m[k] for m in blocks) / total_sci
                for k in ("left", "right", "joint", "touched")}
    isotropic = math.fsum(row["math_delta_overlap"]["focused_isotropic_fraction"] * row["science_update"]["energy"]
                          for row in rows) / total_sci
    overlaps["focused_overlap_over_isotropic"] = overlaps["touched_energy_fraction"] / isotropic
    overlaps["focused_rank_mean"] = mean(m["focused_rank"] for m in blocks)
    overlaps["signed_update_cosine"] = (math.fsum(m["signed_inner"] for m in blocks)
                                        / (science_metrics["delta_frobenius"] * math_metrics["delta_frobenius"]))
    probes = [
        dict(relative_norm=length,
             mean_D64=mean(r["science_weight"]["probes"][i]["D"] for r in rows),
             mean_A64=mean(r["science_weight"]["probes"][i]["A"] for r in rows))
        for i, length in enumerate(LENGTHS)
    ]
    write(dest / "spectra_summary.json", dict(
        arm=plan["arm"], base=plan["base"], math_fp32=plan["math_fp32"],
        math_stage=dict(precision="FP32 Math actor minus initial base", **math_metrics),
        science_stage=dict(precision="FP32 Science actor minus actual BF16 stage input", **science_metrics),
        science_in_math_delta_head=overlaps, science_equal_norm=probes,
    ))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
