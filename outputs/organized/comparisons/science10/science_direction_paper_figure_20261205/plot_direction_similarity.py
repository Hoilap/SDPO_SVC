"""Plot rank-truncated Science10-to-Science50 update alignment for five methods."""
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RANKS = (1, 8, 32, 64)
LAYERS = (0, 17, 35)
PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj"}
STUDIES = (
    "science10_direction_similarity_20261202",
    "sdpo/seq_js_sdpo_678254_science10_20261203",
    "science_direction_674056_674752_20261204",
)


@dataclass(frozen=True)
class Method:
    key: str
    label: str
    science10_job: int
    learning_rate: float
    math_steps: tuple[int, int]
    color: str
    marker: str
    linestyle: str


METHODS = (
    Method("sdpo_lr1e6", "Dense JS SDPO", 681998, 1e-6, (50, 50), "#3266A2", "o", "-"),
    Method("sst_lr1e5", "SDPO-SST", 681999, 1e-5, (50, 50), "#09816D", "s", "--"),
    Method("tail_adamw", "TailAdamW SDPO", 674056, 1e-5, (10, 50), "#7663A0", "^", "-."),
    Method("grpo_lr1e6", "GRPO", 680939, 1e-6, (50, 50), "#6C747A", "v", "--"),
    Method("seq_reward", "Seq-reward SDPO", 684019, 1e-6, (50, 50), "#BF461D", "D", "-"),
)
FOCUS = "seq_reward"


def load():
    source = ROOT.parent / STUDIES[0] / "stratified.jsonl"
    rows = {m.key: {} for m in METHODS}
    for line in source.read_text().splitlines():
        matrix = json.loads(line)
        arm = matrix["arm"]
        if arm in rows:
            record, = (row for row in matrix["comparisons"] if row["ref"] == "science50")
            if matrix["matrix"] in rows[arm]:
                raise ValueError("Duplicate stratified matrix")
            rows[arm][matrix["matrix"]] = record

    common = set(rows["grpo_lr1e6"])
    for key, study in zip(("seq_reward", "tail_adamw"), STUDIES[1:], strict=True):
        with (ROOT.parent / study / "per_matrix.csv").open() as stream:
            full = list(csv.DictReader(stream))
        if len(full) != 252 or len({r["matrix"] for r in full}) != 252:
            raise ValueError(f"Expected 252 distinct matrices in {study}")
        rows[key] = {r["matrix"]: r for r in full if r["matrix"] in common}

    if len(common) != 21 or any(set(r) != common for r in rows.values()):
        raise ValueError("All five methods must cover the same 21 matrices")
    for layer in LAYERS:
        found = {n.split(".")[-2] for n in common if int(n.split(".")[2]) == layer}
        if found != PROJECTIONS:
            raise ValueError(f"Unexpected projection coverage in layer {layer}")
    order = sorted(common, key=lambda n: (int(n.split(".")[2]), n))
    values = {arm: {k: [float(table[n][f"top_cosine_{k}"]) for n in order] for k in RANKS}
              for arm, table in rows.items()}
    if any(not -1 <= v <= 1 or not math.isfinite(v)
           for ranks in values.values() for points in ranks.values() for v in points):
        raise ValueError("Invalid cosine")
    return order, values


def write_data(names, values):
    with (ROOT / "figure_data.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "science10_job", "science_learning_rate", "math_steps_before_science10",
                         "math_steps_before_science50", "matrix", "retained_rank", "signed_cosine"))
        for method in METHODS:
            for rank in RANKS:
                for name, cosine in zip(names, values[method.key][rank], strict=True):
                    writer.writerow((method.label, method.science10_job, method.learning_rate,
                                     *method.math_steps, name, rank, cosine))


def swarm_offsets(points):
    """Move close points onto neighbouring lanes without changing their x values."""
    offsets = [0.0] * len(points)
    placed = []
    for index in sorted(range(len(points)), key=points.__getitem__):
        x = points[index]
        for offset in (0, 0.105, -0.105, 0.210, -0.210, 0.315, -0.315):
            if all(((x - px) / .027)**2 + ((offset - py) / .10)**2 >= 1 for px, py in placed):
                break
        offsets[index] = offset
        placed.append((x, offset))
    return offsets


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8B949C")
    ax.tick_params(length=3, width=.65, color="#8B949C", pad=5)


def panel_heading(ax, letter, title):
    ax.text(0, 1.085, letter, transform=ax.transAxes, fontsize=12, weight="bold",
            ha="left", va="baseline", color="#15202B")
    ax.text(.085, 1.085, title, transform=ax.transAxes, fontsize=9.5, weight="semibold",
            ha="left", va="baseline", color="#15202B")


def draw(values):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": "#24313C",
        "axes.labelcolor": "#24313C", "axes.labelsize": 9,
        "xtick.color": "#34434F", "ytick.color": "#34434F",
        "axes.linewidth": .7, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "axes.unicode_minus": True,
    })
    fig, (rank_ax, dot_ax) = plt.subplots(
        1, 2, figsize=(8.15, 3.32), gridspec_kw={"width_ratios": (1.0, 1.14)})
    fig.subplots_adjust(left=.101, right=.978, top=.853, bottom=.222, wspace=.57)

    style_axis(rank_ax)
    panel_heading(rank_ax, "A", "Science10 vs. Science50 by rank")
    rank_ax.set_ylim(-.105, .825)
    rank_ax.set_yticks([0, .2, .4, .6, .8])
    rank_ax.yaxis.grid(color="#E5E9ED", linewidth=.75)
    rank_ax.axhline(0, color="#929BA2", linestyle=(0, (3, 3)), linewidth=.85, zorder=1)
    at = list(range(len(RANKS)))
    for method in METHODS:
        selected = method.key == FOCUS
        rank_ax.plot(
            at, [mean(values[method.key][k]) for k in RANKS],
            color=method.color, marker=method.marker, linestyle=method.linestyle,
            markersize=5.7 if selected else 5.2, linewidth=2.1 if selected else 1.4,
            markeredgecolor="white", markeredgewidth=.55, zorder=5 if selected else 3)
    rank_ax.set_xlim(-.19, 3.19)
    rank_ax.set_xticks(at, [str(k) for k in RANKS])
    rank_ax.set_xlabel("Retained SVD rank")
    rank_ax.set_ylabel("Mean signed cosine", labelpad=5)

    style_axis(dot_ax)
    panel_heading(dot_ax, "B", "Rank-8 update alignment")
    dot_ax.spines["left"].set_visible(False)
    dot_ax.tick_params(axis="y", length=0, pad=7)
    dot_ax.set_ylim(len(METHODS) - .49, -.59)
    dot_ax.set_yticks(range(len(METHODS)), [m.label for m in METHODS])
    dot_ax.set_xlim(-.17, 1.12)
    dot_ax.set_xticks([0, .2, .4, .6, .8])
    dot_ax.set_xlabel("Signed cosine")
    dot_ax.xaxis.grid(color="#EBEEF1", linewidth=.7)
    dot_ax.axvline(0, color="#929BA2", linestyle=(0, (3, 3)), linewidth=.85, zorder=1)
    dot_ax.axvline(.92, color="#E0E5E9", linewidth=.75, zorder=1)
    focus_row = next(i for i, method in enumerate(METHODS) if method.key == FOCUS)
    dot_ax.axhspan(focus_row - .44, focus_row + .44, color="#FFF0E9", alpha=.85, linewidth=0, zorder=0)
    dot_ax.text(1.02, -.40, "Mean", ha="center", va="center", color="#56636D", fontsize=7.3)

    for pos, (method, label) in enumerate(zip(METHODS, dot_ax.get_yticklabels(), strict=True)):
        label.set_color(method.color)
        points = values[method.key][8]
        selected = method.key == FOCUS
        if selected:
            label.set_fontweight("bold")
        dot_ax.scatter(points, [pos + d for d in swarm_offsets(points)], s=12,
                       color=method.color, alpha=.46 if selected else .39, edgecolors="none", zorder=3)
        dot_ax.scatter([mean(points)], [pos], s=42 if selected else 36, marker=method.marker,
                       color=method.color, edgecolors="white", linewidths=.7, zorder=5)
        dot_ax.text(1.02, pos, f"{mean(points):.4f}", ha="center", va="center",
                    color=method.color, fontsize=8, weight="bold" if selected else "normal")

    fig.text(.101, .071, "21 matched matrices from layers 0, 17 and 35",
             color="#56636D", size=7.7, ha="left")
    fig.text(.978, .071, "Small dots denote matrices and large markers denote means",
             color="#56636D", size=7.7, ha="right")
    stem = ROOT / "science_update_alignment"
    metadata = {"Title": "Dominant Science update alignment across five methods"}
    for extension in ("pdf", "svg", "png"):
        fig.savefig(stem.with_suffix(f".{extension}"), dpi=600, facecolor="white", metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    matrices, alignment = load()
    write_data(matrices, alignment)
    draw(alignment)
