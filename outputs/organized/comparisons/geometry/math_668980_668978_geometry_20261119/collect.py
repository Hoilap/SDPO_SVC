"""Validate every matrix and export the paired MATH analysis."""

import csv
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "math_575705_geometry_20261117"))
from summarize_checkpoint_svd import summarize_rows

MODELS = {668980: 50, 668978: 10}
PARTS = 8
FIELDS = {
    "delta_frobenius_norm": "delta_frobenius_norm",
    "relative_delta_frobenius_norm": "relative_delta_frobenius_norm",
    "bottom50_frobenius_norm": "bottom50pct_norm",
    "E_bottom50": "bottom50pct_energy_fraction",
    "top1_frobenius_norm": "top1pct_norm",
    "E_top1": "top1pct_energy_fraction",
    "E_top10": "top10pct_energy_fraction",
    "E_bottom10": "bottom10pct_energy_fraction",
    "mean_matrix_stable_rank": "mean_matrix_stable_rank",
    "pooled_nss": "pooled_nss",
    "mean_matrix_nss": "mean_matrix_nss",
    "mean_max_principal_angle_deg": "mean_max_principal_angle_deg",
    "global_max_principal_angle_deg": "max_principal_angle_deg",
}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_model(job, step, analysis_job):
    records = {}
    settings = None
    for part in range(PARTS):
        folder = ROOT / str(job) / f"part_{part}"
        meta = json.loads((folder / "metadata.json").read_text())
        names = meta.pop("matrix_names")
        if meta.pop("part") != part or meta["parts"] != PARTS or meta["job"] != job or meta["step"] != step:
            raise ValueError(f"Unexpected analysis provenance at {folder}")
        if meta["trained_storage"] != {"F32": 252} or meta["base_storage"] != {"BF16": 252}:
            raise ValueError(f"Unexpected weight storage types at {folder}")
        if settings is None:
            settings = meta
        if meta != settings:
            raise ValueError(f"Inconsistent analysis settings at {folder}")
        rows = [json.loads(line) for line in (folder / "matrices.jsonl").read_text().splitlines()]
        if [row["matrix"] for row in rows] != names or records.keys() & set(names):
            raise ValueError(f"Missing, reordered, or duplicate matrix records at {folder}")
        task = list(MODELS).index(job) * PARTS + part
        log = (ROOT / "logs" / f"{analysis_job}_{task}.out").read_text()
        hits = re.findall(r"BASE CACHE HIT (model\.layers\.\d+\.[a-z_]+\.[a-z_]+\.weight)", log)
        if sorted(hits) != sorted(names) or "BASE CACHE SAVED " in log:
            raise ValueError(f"Unexpected cache use in array task {task}")
        records.update((row["matrix"], row) for row in rows)
    if len(records) != 252:
        raise ValueError(f"Incomplete matrix coverage for {job}")
    for name, row in records.items():
        s = row["spectrum"]
        g = row["geometry"]
        values = s["singular_values"]
        if (len(values) != min(s["shape"]) or not all(math.isfinite(v) and v >= 0 for v in values)
                or any(a < b for a, b in zip(values, values[1:]))):
            raise ValueError(f"Invalid singular values for {job}/{name}")
        energy = math.fsum(v * v for v in values)
        if not math.isclose(math.sqrt(energy), row["direct_delta_norm"], rel_tol=1e-5, abs_tol=1e-12):
            raise ValueError(f"Invalid update energy for {job}/{name}")
        if not math.isclose(g["nss"] ** 2, g["spectral_change_sq"] / g["base_energy"], rel_tol=1e-12):
            raise ValueError(f"Invalid NSS for {job}/{name}")
        if not 0 <= g["max_principal_angle_deg"] <= 90:
            raise ValueError(f"Invalid angle for {job}/{name}")
    settings["matrix_names"] = sorted(records)
    return settings, records


def summarize(records):
    spectra = {name: row["spectrum"] for name, row in records.items()}
    geometry = {name: row["geometry"] for name, row in records.items()}
    values = summarize_rows(spectra, geometry)
    values["mean_matrix_nss"] = math.fsum(g["nss"] for g in geometry.values()) / len(records)
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Nonfinite summary")
    return values


def main():
    analysis_job = (ROOT / "submission.txt").read_text().strip().split(";")[0]
    metrics, projections, layers, matrices = [], [], [], []
    models, all_records = {}, {}
    for job, step in MODELS.items():
        metadata, records = read_model(job, step, analysis_job)
        summary = summarize(records)
        identity = dict(job=job, math_step=step)
        model = dict(metadata=metadata, aggregate=summary, projections={}, layers={})
        models[job] = model
        all_records[job] = records
        metrics.append(dict(**identity, **{key: summary[source] for key, source in FIELDS.items()}))
        pnames = sorted({name.rsplit(".", 2)[-2] for name in records})
        lnames = sorted({int(name.split(".layers.")[1].split(".")[0]) for name in records})
        if len(pnames) != 7 or lnames != list(range(36)):
            raise ValueError(f"Unexpected layer or projection count in {job}")
        for projection in pnames:
            rows = {n: row for n, row in records.items() if n.endswith(f".{projection}.weight")}
            result = summarize(rows)
            model["projections"][projection] = result
            projections.append(dict(**identity, projection=projection, **result))
        for layer in lnames:
            rows = {n: row for n, row in records.items() if f".layers.{layer}." in n}
            result = summarize(rows)
            model["layers"][layer] = result
            layers.append(dict(**identity, layer=layer, **result))
        for name in sorted(records):
            row = records[name]
            values = summarize({name: row})
            matrices.append(dict(**identity, matrix=name, **(values | row["geometry"])))
        maximum = max(records, key=lambda name: records[name]["geometry"]["max_principal_angle_deg"])
        model["largest_angle_matrix"] = maximum

    first, second = all_records.values()
    if first.keys() != second.keys() or any(
        first[n]["spectrum"]["shape"] != second[n]["spectrum"]["shape"]
        or first[n]["geometry"]["base_energy"] != second[n]["geometry"]["base_energy"]
        for n in first
    ):
        raise ValueError("The two jobs were not analyzed against matching base matrices")

    write_csv(ROOT / "metrics.csv", metrics)
    write_csv(ROOT / "metrics_by_projection.csv", projections)
    write_csv(ROOT / "metrics_by_layer.csv", layers)
    write_csv(ROOT / "metrics_by_matrix.csv", matrices)
    with (ROOT / "metrics_transposed.csv").open("w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["metric", *(f"{job}_step_{step}" for job, step in MODELS.items())])
        out.writerows([metric, *(r[metric] for r in metrics)] for metric in FIELDS)
    result = dict(analysis_job=analysis_job, cache_hits={job: len(rows) for job, rows in all_records.items()},
                  models=models)
    tmp = ROOT / "metrics.json.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, ROOT / "metrics.json")
    print(f"{analysis_job}: verified 252 projection matrices and 252 cache hits for each training job")


if __name__ == "__main__":
    main()
