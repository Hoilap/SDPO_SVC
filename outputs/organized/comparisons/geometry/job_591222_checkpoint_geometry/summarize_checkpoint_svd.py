"""Join exact update spectra and full-weight spectral geometry without loading weights."""

import argparse
import csv
import json
import math
from pathlib import Path


def summarize_rows(spectra, geometry):
    names = sorted(spectra)
    if set(names) != set(geometry):
        raise ValueError("Update spectra and weight geometry contain different matrices")
    energy = math.fsum(spectra[n]["delta_norm"] ** 2 for n in names)
    base_energy = math.fsum(geometry[n]["base_energy"] for n in names)
    spectral_change = math.fsum(geometry[n]["spectral_change_sq"] for n in names)
    parts = {key: 0.0 for key in ("top_single", "top1pct", "top10pct", "bottom10pct", "bottom50pct")}
    stable_ranks = []
    for name in names:
        row = spectra[name]
        squares = [v * v for v in row["singular_values"]]
        rank = len(squares)
        for key, count in (("top_single", 1), ("top1pct", math.ceil(rank / 100)),
                           ("top10pct", math.ceil(rank / 10))):
            parts[key] += math.fsum(squares[:count])
        for key, count in (("bottom10pct", rank // 10), ("bottom50pct", rank // 2)):
            parts[key] += math.fsum(squares[-count:]) if count else 0.0
        stable_ranks.append(row["stable_rank"])
    result = dict(matrix_count=len(names), delta_frobenius_norm=math.sqrt(energy),
                  relative_delta_frobenius_norm=math.sqrt(energy / base_energy),
                  pooled_nss=math.sqrt(spectral_change / base_energy),
                  mean_matrix_stable_rank=math.fsum(stable_ranks) / len(stable_ranks),
                  mean_max_principal_angle_deg=math.fsum(geometry[n]["max_principal_angle_deg"]
                                                        for n in names) / len(names),
                  max_principal_angle_deg=max(geometry[n]["max_principal_angle_deg"] for n in names))
    for key, value in parts.items():
        result[key + "_norm"] = math.sqrt(value)
        result[key + "_energy_fraction"] = value / energy if energy else 0.0
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    args = parser.parse_args()
    root = args.analysis
    delta = json.loads((root / "delta_spectrum.json").read_text())
    geometry_summary = json.loads((root / "weight_geometry/summary.json").read_text())
    geometry = {r["matrix"]: r for r in map(json.loads,
                (root / "weight_geometry/matrices.jsonl").read_text().splitlines())}
    spectra = delta["matrices"]
    if len(geometry) != len(spectra):
        raise ValueError("Geometry records are incomplete or contain multiple model labels")
    projections = sorted({name.rsplit(".", 2)[-2] for name in spectra})
    layers = sorted({name.split(".layers.")[1].split(".")[0] for name in spectra}, key=int)

    def group(names):
        return summarize_rows({n: spectra[n] for n in names}, {n: geometry[n] for n in names})

    result = dict(base=delta["base"], trained=delta["trained"],
                  definitions=dict(scope="Attention/MLP q,k,v,o,gate,up,down projection weights only; embeddings, lm_head and norms excluded.",
                      update="delta W = checkpoint W - initial base W; exact FP32 SVD.",
                      top_single="Largest one singular value per matrix.",
                      top1pct="Largest ceil(rank/100) singular values per matrix.",
                      bottom50pct="Smallest floor(rank/2) singular values per matrix.",
                      energy_fraction="Sum selected sigma(delta W)^2 / sum all sigma(delta W)^2, pooled over matrices.",
                      pooled_nss="sqrt(sum ||sigma(W_checkpoint)-sigma(W_base)||_2^2 / sum ||sigma(W_base)||_2^2); full-weight spectra from FP64 smaller-Gram eigh.",
                      principal_angle="Top-64 left singular subspaces of W itself, in degrees.",
                      relative_delta="sqrt(sum ||delta W||_F^2 / sum ||W_base||_F^2)."),
                  aggregate=group(spectra),
                  projections={p: group([n for n in spectra if n.endswith(p + ".weight")]) for p in projections},
                  layers={layer: group([n for n in spectra if ".layers." + layer + "." in n]) for layer in layers},
                  geometry_metadata=geometry_summary["metadata"])
    (root / "checkpoint_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (root / "checkpoint_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["scope", *result["aggregate"]])
        writer.writeheader()
        for label, metrics in [("all", result["aggregate"]), *result["projections"].items(),
                               *(("layer_" + k, v) for k, v in result["layers"].items())]:
            writer.writerow(dict(scope=label, **metrics))
    print(json.dumps(result["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
