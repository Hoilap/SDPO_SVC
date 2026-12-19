"""Plot the matched Math50 results on their original score scales."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from analyze import ROOT, correlations, matched_results

COLORS = {1e-6: "#147A85", 1e-5: "#AD5622"}
COLLAPSED_RUN = 675297
LABELS = {
    668499: "GRPO", 668980: "SDPO 1e−5", 669355: "SDPO 1e−6", 674031: "SST",
    673997: "Rescale 1e−5", 676907: "Rescale 1e−6", 668478: "Abs adv. 1e−5",
    705318: "Abs adv. 1e−6", 675297: "Sequence 1e−5", 678254: "Sequence 1e−6", 737688: "RLCSD",
}


def panel(ax, rows, outcome, title, ylabel, y_limits, offsets):
    stats = correlations(rows, "plot", outcome)
    ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=27)
    ax.text(0, 1.025, f"n = {stats['n']}    Pearson r = {stats['pearson']:+.2f}    Spearman ρ = {stats['spearman']:+.2f}",
            transform=ax.transAxes, fontsize=9, color="#445468")
    ax.set(xlim=(-12, 455), ylim=y_limits, xlabel="Math update effective rank", ylabel=ylabel)
    ax.xaxis.set_major_locator(MultipleLocator(100))
    ax.grid(axis="y", color="#E1E7ED", linewidth=.75)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A7B2BE")
    ax.tick_params(length=3, colors="#445468")
    for row in rows:
        job = row["math_job"]
        x, y = row["effective_rank_energy"], row[outcome]
        ax.scatter(x, y, color=COLORS[row["lr"]], s=34, marker="X" if job == COLLAPSED_RUN else "o", zorder=3)
        if job in offsets:
            dx, dy = offsets[job]
            ax.annotate(LABELS[job], (x, y), xytext=(dx, dy), textcoords="offset points",
                        ha="right" if dx < 0 else "left", va="center", fontsize=8,
                        arrowprops=dict(arrowstyle="-", color="#A7B2BE", shrinkA=3, shrinkB=4, lw=.65))


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": "#172434"})
    rows = [row for row in matched_results() if row["checkpoint_precision"] == "FP32" and row["math_steps"] == 50]
    stable = [row for row in rows if row["math_job"] != COLLAPSED_RUN]
    complete = [row for row in rows if row["plasticity"] is not None]
    fig, axes = plt.subplots(1, 3, figsize=(13.9, 4.5), layout="constrained")
    panel(axes[0], rows, "math_diagonal", "A  Math diagonal", "Mean AIME and Math500", (-3, 66),
          {675297: (-12, 15)})
    panel(axes[1], stable, "math_diagonal", "B  Math diagonal without 675297", "Mean AIME and Math500", (58.6, 63.2),
          {668499: (-10, 9), 668980: (-8, 22), 669355: (-13, -11), 674031: (9, -5), 673997: (-5, -9),
           676907: (-12, -9), 668478: (-5, 12), 705318: (-10, 15), 678254: (9, -6), 737688: (-8, -10)})
    panel(axes[2], complete, "plasticity", "C  Four-stage plasticity", "Mean of six diagonal benchmark scores", (47, 66),
          {668499: (-10, 11), 668980: (-9, -5), 669355: (-12, -18), 674031: (12, 6), 676907: (-10, 10),
           678254: (12, -5), 737688: (8, 9)})
    handles = [Line2D([], [], marker="o", color=color, linestyle="none", label=f"Math LR {lr:.0e}")
               for lr, color in COLORS.items()]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(ROOT / "effective-rank-vs-plasticity.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
