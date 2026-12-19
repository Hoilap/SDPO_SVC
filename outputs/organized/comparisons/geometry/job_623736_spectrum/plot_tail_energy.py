"""Plot cumulative bottom-k-percent energy from saved exact SVD summaries."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--include-grpo", action="store_true")
args = parser.parse_args()
data = json.loads((root / "tail_energy_curve.json").read_text())
ks = data["k_percent"]
series = data["series"]
suffix = ""
if args.include_grpo:
    grpo = json.loads((root / "grpo_tail_energy_curve.json").read_text())
    assert grpo["k_percent"] == ks
    series.update(grpo["series"])
    suffix = "_with_grpo"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(9, 6.4))
colors = {"Dense JS": "#2166ac", "Sequence JS": "#d6604d", "GRPO 122088 (historical)": "#238b45"}
styles = {"Dense JS": "-", "Sequence JS": "--", "GRPO 122088 (historical)": "-."}
for label, values in series.items():
    ax.plot(ks, values, label=label, color=colors[label],
            linestyle=styles[label], linewidth=2.3)
ax.set(xlim=(0, 100), ylim=(0, 102), xlabel="k (%)",
       ylabel="Energy in bottom k% of singular values (%)",
       title="Math weight updates: cumulative spectral tail energy")
ax.xaxis.set_major_locator(MultipleLocator(10))
ax.yaxis.set_major_locator(MultipleLocator(10))
ax.grid(alpha=0.2)
ax.legend(loc="upper left", frameon=False)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
inset = ax.inset_axes([0.13, 0.38, 0.46, 0.38])
for label, values in series.items():
    inset.plot(ks[:51], values[:51], color=colors[label],
               linestyle=styles[label], linewidth=1.8)
inset.set(xlim=(0, 50), ylim=(0, max(values[50] for values in series.values()) * 1.05),
          title="Tail detail: k ≤ 50%")
inset.tick_params(labelsize=9)
inset.title.set_fontsize(10)
inset.grid(alpha=0.2)
note = "Dense JS: job 579948; Sequence JS: job 623736. Final cumulative weight updates."
if args.include_grpo:
    note = ("Dense JS: 579948; Sequence JS: 623736; GRPO: 122088. Same base, Math boundaries.\n"
            "GRPO 122088: warmup=10, max response=8192; JS runs: warmup=0, max response=2048.")
fig.text(0.12, 0.035,
         "Per matrix: bottom floor(rank × k / 100) singular values.\n"
         "Energy = sum of squared singular values, pooled across 252 projection matrices.\n"
         + note,
         fontsize=9, color="#555555", va="bottom")
fig.subplots_adjust(left=0.12, right=0.97, bottom=0.22, top=0.91)
for ext in ["png", "pdf", "svg"]:
    fig.savefig(root / f"tail_energy_curve{suffix}.{ext}", dpi=220)
with (root / f"tail_energy_curve{suffix}.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["k_percent", *series])
    writer.writerows([k, *(values[i] for values in series.values())]
                     for i, k in enumerate(ks))
