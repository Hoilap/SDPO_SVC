"""Plot benchmark retention and spectrum energies for the two 1e-6 arms."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare import ROOT, results


plt.rcParams.update({"font.size": 11, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c3c9d0",
                     "axes.labelcolor": "#263645", "text.color": "#172434"})
rows = results()
colors = ("#a8563b", "#167a76")
labels = [f"{r['method']} ({r['job']})" for r in rows]
projection = all("p99_tail_to_tail_pct" in row for row in rows)
fig, axes = plt.subplots(1, 3 if projection else 2,
                         figsize=(14 if projection else 10.7, 4.5), layout="constrained")
fig.suptitle("Math to Science at learning rate 1e-6", fontsize=17, fontweight="bold")


def grouped(ax, categories, keys, title, xlabel, fmt):
    for j, (row, color, label) in enumerate(zip(rows, colors, labels, strict=True)):
        for i, key in enumerate(keys):
            val = row[key]
            offset = -.18 if j == 0 else .18
            ax.barh(i + offset, val, height=.32, color=color, label=label if i == 0 else None)
            ax.annotate(fmt.format(val), (val, i + offset), xytext=(4 if val >= 0 else -4, 0),
                        textcoords="offset points", ha="left" if val >= 0 else "right", va="center", fontsize=10)
    ax.set_yticks(range(len(categories)), categories)
    ax.invert_yaxis()
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#e6e9ee")
    ax.set_axisbelow(True)
    ax.axvline(0, linewidth=.8, color="#8795a2")


grouped(axes[0], ["AIME24/25", "MATH-500", "Math pooled"],
        ["math_change_pp", "math500_change_pp", "math_pooled_change_pp"],
        "Math retention", "Score change (percentage points)", "{:+.2f}")
axes[0].set_xlim(-4.05, 0.95)
axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.11), ncols=2, frameon=False, fontsize=10)
grouped(axes[1], ["Top 1%", "Bottom 50%"], ["delta_top1_energy_pct", "delta_bottom50_energy_pct"],
        "Update's own singular spectrum", "Share of update energy (%)", "{:.2f}")
axes[1].set_xlim(0, 27)


if projection:
    ax = axes[2]
    blocks = ("head_to_head", "head_to_tail", "tail_to_head", "tail_to_tail")
    block_colors = ("#263d5d", "#5978a5", "#a2b5d1", "#45a79c")
    for y, row in enumerate(rows):
        left = 0
        for block, color in zip(blocks, block_colors, strict=True):
            x = row[f"p99_{block}_pct"]
            ax.barh(y, x, left=left, height=.48, color=color, label=block.replace("_to_", " → ") if y == 0 else None)
            if x >= 11:
                ax.text(left + x / 2, y, f"{x:.1f}", va="center", ha="center",
                        color="white" if color in block_colors[:2] else "#152633")
            left += x
    ax.set_yticks(range(len(rows)), [r["method"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_title("Fixed Math singular subspaces", loc="left")
    ax.set_xlabel("Energy share at the 99% split (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.11), ncols=2, frameon=False, fontsize=8)

fig.savefig(ROOT / "comparison.png", dpi=180, facecolor="white")
