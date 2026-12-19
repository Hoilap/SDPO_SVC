"""Create comparable stage-local Bottom-50% bars and a results CSV."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
data = json.loads((root / "summary.json").read_text())
rows = {(r["method"], r["stage"]): r for r in data["results"]}
stages = ["science", "tool", "code"]
colors = {"grpo": "#238b45", "sdpo": "#2166ac"}
labels = {"grpo": "GRPO 122088", "sdpo": "SDPO Dense JS (579948 chain)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, axes = plt.subplots(1, 2, figsize=(11, 5.3))
x = np.arange(3)
for ax, field, title, ylabel in [
    (axes[0], "bottom50_norm", "Absolute spectral-tail update", "Bottom-50% Frobenius norm"),
    (axes[1], "bottom50_energy_pct", "Normalized spectral-tail energy", "Bottom-50% energy (%)"),
]:
    for method, shift in [("grpo", -0.19), ("sdpo", 0.19)]:
        values = [rows[method, stage][field] for stage in stages]
        bars = ax.bar(x + shift, values, width=0.36, color=colors[method], label=labels[method])
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=4, fontsize=10)
    ax.set_xticks(x, [s.title() for s in stages])
    ax.set(title=title, ylabel=ylabel)
    ax.set_ylim(0, max(row[field] for row in rows.values()) * 1.18)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="upper center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 0.94))
fig.suptitle("Full-parameter stage-local weight-update spectra", y=1.0, fontsize=15)
fig.text(0.09, 0.035,
         "Each delta = stage-end weights minus that stage's initialization; pooled across 252 projection matrices.\n"
         "SDPO: Science 579949, Tool/Code 588595, continuing Math 579948.\n"
         "Historical comparison: GRPO warmup=10, response=8192; SDPO warmup=0, response=2048.",
         fontsize=9, color="#555555")
fig.subplots_adjust(left=0.09, right=0.98, bottom=0.25, top=0.79, wspace=0.3)
for ext in ["png", "pdf", "svg"]:
    fig.savefig(root / f"bottom50_comparison.{ext}", dpi=220, bbox_inches="tight")

fields = ["method", "stage", "training_job_id", "total_norm", "bottom50_norm",
          "bottom50_energy_fraction", "bottom50_energy_pct", "base", "trained"]
with (root / "comparison.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(data["results"])
for stage in stages:
    g, s = rows["grpo", stage], rows["sdpo", stage]
    print(stage, "GRPO", g["bottom50_norm"], g["bottom50_energy_pct"],
          "SDPO", s["bottom50_norm"], s["bottom50_energy_pct"],
          "SDPO relative tail norm %", 100*(s["bottom50_norm"]/g["bottom50_norm"]-1),
          "SDPO tail energy difference pp", s["bottom50_energy_pct"]-g["bottom50_energy_pct"])
