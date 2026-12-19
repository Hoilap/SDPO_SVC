"""Compare pooled Math update norms, spectral components, and bottom-k curves."""

import argparse
import csv
import json
import math
from pathlib import Path


def component_metrics(rows):
    energy = top1 = tail10 = tail50 = top64 = active_tail = 0.0
    for row in rows:
        values = row["singular_values"]
        rank = row["rank_slots"]
        if rank != len(values) or rank == 0:
            raise ValueError("Invalid singular-value count")
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("Invalid singular values")
        if not all(a >= b for a, b in zip(values, values[1:])):
            raise ValueError("Singular values are not sorted")
        squares = [v * v for v in values]
        energy += math.fsum(squares)
        top1 += math.fsum(squares[:max(1, math.ceil(rank / 100))])
        n10, n50 = rank // 10, rank // 2
        tail10 += math.fsum(squares[-n10:]) if n10 else 0.0
        tail50 += math.fsum(squares[-n50:]) if n50 else 0.0
        active = min(64, rank)
        top64 += math.fsum(squares[:active])
        active_tail += math.fsum(squares[active - active // 2:active])
    fraction = lambda part: part / energy if energy else 0.0
    return {
        "full_norm": math.sqrt(energy),
        "top1_norm": math.sqrt(top1), "top1_energy_fraction": fraction(top1),
        "top1_norm_ratio": math.sqrt(fraction(top1)),
        "bottom10_norm": math.sqrt(tail10), "bottom10_energy_fraction": fraction(tail10),
        "bottom50_norm": math.sqrt(tail50), "bottom50_energy_fraction": fraction(tail50),
        "top64_energy_fraction": fraction(top64),
        "active_bottom32_norm": math.sqrt(active_tail),
        "active_bottom32_energy_fraction": active_tail / top64 if top64 else 0.0,
    }


def summarize(spectra):
    result = {"definition": "Per-matrix singular slots; pooled squared singular values over all projection matrices. "
              "Top-1% uses ceil(rank/100); bottom-k% uses floor(rank*k/100). "
              "These are final cumulative weight updates relative to the base, not gradients.",
              "comparability": "GRPO is a historical configuration. OPSD uses n=1, ground-truth answers, "
              "full-vocabulary reverse KL and a current-weight teacher; JS uses n=4, "
              "rollout/environment feedback, top-100-plus-tail JS and an EMA teacher.",
              "k_percent": list(range(101)), "models": {}}
    reference = next(iter(spectra.values()))
    for label, data in spectra.items():
        if data["method"] != "exact_fp32_svdvals" or data["base"] != reference["base"]:
            raise ValueError("Spectrum methods or base models differ")
        matrices = data["matrices"]
        if matrices.keys() != reference["matrices"].keys():
            raise ValueError("Projection matrix names differ")
        for name, row in matrices.items():
            if row["shape"] != reference["matrices"][name]["shape"]:
                raise ValueError(f"Projection shapes differ: {name}")
        metrics = component_metrics(list(matrices.values()))
        total = math.fsum(v*v for row in matrices.values() for v in row["singular_values"])
        curve = []
        for k in result["k_percent"]:
            tail = 0.0
            for row in matrices.values():
                values = row["singular_values"]
                n = len(values) * k // 100
                if n:
                    tail += math.fsum(v*v for v in values[-n:])
            curve.append(100 * tail / total if total else 0.0)
        suffixes = sorted({name.rsplit(".", 2)[-2] for name in matrices})
        projections = {suffix: component_metrics([row for name, row in matrices.items()
                                                  if name.endswith(f"{suffix}.weight")])
                       for suffix in suffixes}
        result["models"][label] = {
            "base": data["base"], "trained": data["trained"], "matrix_count": len(matrices),
            "aggregate": metrics, "projections": projections, "bottom_k_energy_pct": curve}
    return result


def save_summary(summary, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "component_analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
    metrics = next(iter(summary["models"].values()))["aggregate"].keys()
    with (output / "components.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *metrics])
        for label, model in summary["models"].items():
            writer.writerow([label, *(model["aggregate"][key] for key in metrics)])
    with (output / "projection_components.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "projection", *metrics])
        for label, model in summary["models"].items():
            for projection, values in model["projections"].items():
                writer.writerow([label, projection, *(values[key] for key in metrics)])
    with (output / "tail_energy_curves.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k_percent", *summary["models"]])
        for i, k in enumerate(summary["k_percent"]):
            writer.writerow([k, *(m["bottom_k_energy_pct"][i] for m in summary["models"].values())])


def plot_summary(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2166ac", "#d6604d", "#238b45", "#8e44ad"]
    styles = ["-", "--", "-.", ":"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    for limit, filename in [(100, "tail_energy_full"), (10, "tail_energy_bottom10")]:
        fig, ax = plt.subplots(figsize=(9, 6))
        for (label, model), color, style in zip(summary["models"].items(), colors, styles):
            ax.plot(summary["k_percent"][:limit+1], model["bottom_k_energy_pct"][:limit+1],
                    color=color, linestyle=style, linewidth=2.2, label=label)
        ax.set(xlim=(0, limit), ylim=(0, max(m["bottom_k_energy_pct"][limit]
                                          for m in summary["models"].values()) * 1.06),
               xlabel="k (%)", ylabel="Energy in bottom k% of singular values (%)",
               title="Math final weight-update spectra: OPSD reverse KL vs prior runs")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, loc="upper left")
        fig.text(0.12, 0.035, "Same base and projection matrices; pooled squared singular values.\n"
                 "OPSD: n=1, reference answer, full-vocabulary reverse KL, current-weight teacher.\n"
                 "JS: n=4, top-100+tail JS, EMA teacher; GRPO: historical settings.", fontsize=8, va="bottom")
        fig.subplots_adjust(bottom=0.22)
        for ext in ["png", "pdf", "svg"]:
            fig.savefig(output / f"{filename}.{ext}", dpi=220)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectrum", action="append", default=[], help="LABEL=PATH")
    parser.add_argument("--plot-summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.plot_summary:
        args.output.mkdir(parents=True, exist_ok=True)
        plot_summary(json.loads(args.plot_summary.read_text()), args.output)
        return
    if not args.spectrum:
        parser.error("At least one --spectrum is required")
    spectra = {}
    for item in args.spectrum:
        label, path = item.split("=", 1)
        if label in spectra:
            parser.error(f"Duplicate spectrum label: {label}")
        spectra[label] = json.loads(Path(path).read_text())
    summary = summarize(spectra)
    save_summary(summary, args.output)
    for label, model in summary["models"].items():
        print(label, json.dumps(model["aggregate"]), flush=True)


if __name__ == "__main__":
    main()
