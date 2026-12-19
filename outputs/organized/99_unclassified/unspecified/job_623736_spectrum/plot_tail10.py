"""Enlarge the bottom 0–10% spectral energy curves for all three Math runs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

root = Path(__file__).resolve().parent
data = json.loads((root / "tail_energy_curve.json").read_text())
grpo = json.loads((root / "grpo_tail_energy_curve.json").read_text())
series = {**data["series"], **grpo["series"]}
colors = ["#2166ac", "#d6604d", "#238b45"]
styles = ["-", "--", "-."]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(8.4, 5.8))
for (label, values), color, style in zip(series.items(), colors, styles):
    ax.plot(data["k_percent"][:11], values[:11], color=color,
            linestyle=style, linewidth=2.2, marker="o", markersize=3.5,
            label=f"{label}  ({values[10]:.4f}% at k=10)")
ax.set(xlim=(0, 10), ylim=(0, 1.06), xlabel="k (%)",
       ylabel="Energy in bottom k% of singular values (%)",
       title="Math weight updates: bottom 10% spectral tail (enlarged)")
ax.xaxis.set_major_locator(MultipleLocator(1))
ax.yaxis.set_major_locator(MultipleLocator(0.1))
ax.grid(alpha=0.22)
ax.legend(loc="upper left", frameon=False, fontsize=10)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
fig.text(0.13, 0.035,
         "Per-matrix bottom floor(rank × k / 100); squared singular values pooled over 252 matrices.\n"
         "Dense JS: 579948; Sequence JS: 623736; GRPO: 122088. Same base, Math boundaries.\n"
         "Historical GRPO: warmup=10, response=8192; JS runs: warmup=0, response=2048.",
         fontsize=8.5, color="#555555", va="bottom")
fig.subplots_adjust(left=0.13, right=0.97, bottom=0.23, top=0.90)
for ext in ["png", "pdf", "svg"]:
    fig.savefig(root / f"tail_energy_bottom10_with_grpo.{ext}", dpi=240)
