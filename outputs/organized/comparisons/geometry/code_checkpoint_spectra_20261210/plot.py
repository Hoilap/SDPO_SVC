"""Compare Code and Math effective ranks against the same Code evaluations."""

from pathlib import Path
from statistics import linear_regression
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

from summarize import ROOT, coefficients, read_csv

COLORS = {1e-6: "#147A85", 1e-5: "#AD5622"}
LABELS = {668543: "GRPO", 673964: "SDPO 1e−5", 669355: "SDPO 1e−6", 674309: "SST",
          682257: "Rescale", 681989: "Sequence", 737688: "RLCSD"}


def main():
    rows = [row for row in read_csv("summary.csv") if int(row["job_id"]) in LABELS]
    for row in rows:
        row["score_mean8"] = float(row["score_mean8"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True, layout="constrained")
    for ax, field, title in zip(axes, ("effective_rank_energy", "math_effective_rank_energy"),
                                 ("Code update", "Math update"), strict=True):
        stats = coefficients(rows, "FP32 Code20", "score_mean8", field)
        ax.set_title(title, loc="left", weight="bold", pad=24, fontsize=13)
        ax.text(0, 1.02, f"n = {stats['n']}   Pearson r = {stats['pearson']:+.2f}   Spearman ρ = {stats['spearman']:+.2f}",
                transform=ax.transAxes, fontsize=9, color="#445468")
        ax.set_xlabel("Energy effective rank")
        ax.grid(axis="y", color="#E1E7ED", linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=.16, y=.16)
        for row in rows:
            job = int(row["job_id"])
            x, y = float(row[field]), row["score_mean8"]
            ax.scatter(x, y, s=40, color=COLORS[float(row["lr"])], zorder=3)
            dx = -7 if x > 300 else 7
            dy = 9 if job in (668543, 674309, 682257, 681989) else -9
            ax.annotate(LABELS[job], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                        ha="right" if dx < 0 else "left", va="center")
    axes[0].set_ylabel("LiveCodeBench score mean@8 (0–100)")
    legend = [Line2D([], [], marker="o", color=color, linestyle="none", label=f"Code LR {lr:.0e}")
              for lr, color in COLORS.items()]
    fig.legend(handles=legend, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(ROOT / "effective_rank_vs_livecodebench.svg")
    plt.close(fig)


def plot_learning_rates():
    cjk = Path("/mnt/c/Windows/Fonts/msyh.ttc")
    if cjk.is_file():
        font_manager.fontManager.addfont(cjk)
        bold = cjk.with_name("msyhbd.ttc")
        if bold.is_file():
            font_manager.fontManager.addfont(bold)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=cjk).get_name()
    titles = ("全部可比作业", "固定学习率 1e−6") if cjk.is_file() else ("All comparable runs", "Learning rate 1e−6")
    xlabel = "Code 更新的能量有效秩" if cjk.is_file() else "Code update energy effective rank"
    header = "Code 有效秩与 LiveCodeBench 成绩" if cjk.is_file() else "Code effective rank vs. LiveCodeBench"
    rows = [row for row in read_csv("summary.csv") if int(row["job_id"]) in LABELS]
    for row in rows:
        row["score_mean8"] = float(row["score_mean8"])
    low_lr = [row for row in rows if float(row["lr"]) == 1e-6]

    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.65), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(header, fontsize=17, weight="bold")
    for ax, group, title in zip(axes, (rows, low_lr), titles, strict=True):
        stats = coefficients(group, title, "score_mean8", "effective_rank_energy")
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=26)
        ax.text(0, 1.025, f"n = {stats['n']}    Pearson r = {stats['pearson']:+.2f}    Spearman ρ = {stats['spearman']:+.2f}",
                transform=ax.transAxes, fontsize=9, color="#445468")
        ax.set(xlim=(-9, 409), ylim=(40, 62), xlabel=xlabel)
        ax.grid(axis="y", color="#E1E7ED", lw=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ranks = [float(row["effective_rank_energy"]) for row in group]
        scores = [row["score_mean8"] for row in group]
        trend = linear_regression(ranks, scores)
        endpoints = [min(ranks), max(ranks)]
        ax.plot(endpoints, [trend.intercept + trend.slope * x for x in endpoints],
                color="#637488", linestyle="--", lw=1.2, zorder=2)
        for row, x, y in zip(group, ranks, scores, strict=True):
            job = int(row["job_id"])
            ax.scatter(x, y, s=48, color=COLORS[float(row["lr"])], zorder=3)
            dx = -8 if x >= 310 else 8
            dy = 9 if job in (668543, 682257, 681989) else -9
            ax.annotate(LABELS[job], (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8, ha="right" if dx < 0 else "left", va="center")
    axes[0].set_ylabel("LiveCodeBench score mean@8 (0–100)")
    legend = [Line2D([], [], marker="o", color=color, linestyle="none", label=f"Code LR {lr:.0e}")
              for lr, color in COLORS.items()]
    fig.legend(handles=legend, loc="outside lower center", ncols=2, frameon=False)
    for suffix in ("svg", "png"):
        fig.savefig(ROOT / f"code_effective_rank_by_lr.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["--by-learning-rate"]:
        plot_learning_rates()
    else:
        main()
