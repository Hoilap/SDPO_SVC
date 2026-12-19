"""Plot stage-local update ranks against each domain's own held-out scores."""

import csv
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
STAGES = {"math": "Math", "science": "Science", "tool": "ToolUse", "code": "Code"}
DATASETS = {"math": ("AIME", "Math500"), "science": ("GPQA", "SciKnowEval"),
            "tool": ("ToolUse",), "code": ("LiveCodeBench",)}
STYLE = {"AIME": ("#147A85", "o"), "Math500": ("#B8562E", "D"),
         "GPQA": ("#585CAF", "o"), "SciKnowEval": ("#B77816", "D"),
         "ToolUse": ("#287359", "o"), "LiveCodeBench": ("#36668F", "o")}


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def collect():
    scores = {}
    for row in read(ROOT / "verified_scores.csv"):
        scores.setdefault(row["key"], []).append(row)
    points = []
    lineages = read(ROOT.parent / "effective_rank_plasticity_20261210/matched_results.csv")
    for row in lineages:
        if row["checkpoint_precision"] != "FP32" or float(row["lr"]) != 1e-6:
            continue
        key = f"math_{row['math_job']}"
        for score in scores.pop(key):
            points.append(dict(stage="math", job=row["math_job"], method=row["run"], step=row["math_steps"],
                               effective_rank_energy=row["effective_rank_energy"], rank_source=row["rank_source"], **score))
    eligible_lineages = {row["math_job"] for row in lineages if float(row["lr"]) == 1e-6}
    for item in json.loads((ROOT / "stage_inputs.json").read_text()):
        if item["lineage"] not in eligible_lineages:
            continue
        key = item["key"]
        if not (ROOT / f"rank_{key}.csv").is_file():
            continue
        rank, = read(ROOT / f"rank_{key}.csv")
        matrices = read(ROOT / f"per_matrix_{key}.csv")
        assert len(matrices) == len({m["matrix"] for m in matrices}) == int(rank["matrix_count"]) == 252
        assert all(m["end_dtype"] == "torch.float32" for m in matrices)
        assert math.isclose(float(rank["effective_rank_energy"]),
                            mean(float(m["effective_rank_energy"]) for m in matrices), rel_tol=1e-14)
        for score in scores.pop(key):
            target = Path(item["target"])
            evaluated = Path(score["checkpoint"])
            if item["kind"] == "hf":
                assert target == evaluated, (key, target, evaluated)
            else:
                assert target.parents[3] == evaluated.parents[1], (key, target, evaluated)
                assert evaluated.name.startswith("02-science" if item["stage"] == "science" else "03-tool"), key
            points.append(dict(stage=item["stage"], job=item["job"], method=item["method"], step=item["step"],
                               effective_rank_energy=rank["effective_rank_energy"], rank_source=item["target"], **score))
    code_root = ROOT.parent / "code_checkpoint_spectra_20261210"
    code_inputs = {str(item["job_id"]): item["target"] for item in json.loads((code_root / "inputs.json").read_text())}
    for row in read(code_root / "summary.csv"):
        if row["target_dtype"] != "torch.float32" or float(row["lr"]) != 1e-6 or not row["score_mean8"]:
            continue
        points.append(dict(stage="code", key=f"code_{row['job_id']}", job=row["job_id"], method=row["method"], step=row["step"],
                           effective_rank_energy=row["effective_rank_energy"], rank_source=code_inputs[row["job_id"]],
                           dataset="LiveCodeBench", score_mean8=row["score_mean8"], num_questions=400,
                           checkpoint="", score_source=row["evaluation_source"]))
    return points


def scatter(ax, stage, rows, xlabel):
    keys = {row["key"] for row in rows}
    ax.set_title(f"{STAGES[stage]}  ·  LR 1e−6  ·  n = {len(keys)}", loc="left", weight="bold", pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Score mean@8 (0–100)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE6EC", linewidth=.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#96A5B5")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    xmax = max(float(row["effective_rank_energy"]) for row in rows)
    scores = [float(row["score_mean8"]) for row in rows]
    pad = (max(scores) - min(scores)) * .13
    ax.set(xlim=(-.04 * xmax, 1.07 * xmax), ylim=(max(-2, min(scores) - pad), min(102, max(scores) + pad)))
    for dataset in DATASETS[stage]:
        series = [row for row in rows if row["dataset"] == dataset]
        assert len(series) == len(keys)
        color, marker = STYLE[dataset]
        hollow = marker == "D"
        ax.scatter([float(row["effective_rank_energy"]) for row in series],
                   [float(row["score_mean8"]) for row in series],
                   s=52 if hollow else 37, facecolor="none" if hollow else color, marker=marker,
                   alpha=.88, edgecolor=color if hollow else "white", linewidth=1.25 if hollow else .45,
                   label=dataset)
    ax.legend(loc="upper left", frameon=False, ncols=len(DATASETS[stage]), columnspacing=1.1)


def main():
    points = collect()
    with (ROOT / "plot_data_lr1e6.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    font_dir = Path("/mnt/c/Windows/Fonts")
    cjk = font_dir / "msyh.ttc"
    xlabel = "Energy effective rank of the stage update"
    title = "Stage-update effective rank and diagonal performance"
    if cjk.is_file():
        for font in (cjk, font_dir / "msyhbd.ttc"):
            if font.is_file():
                font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=cjk).get_name()
        xlabel = "本阶段更新的能量有效秩"
        title = "四个领域的更新有效秩与对角线成绩"
    plt.rcParams.update({"font.size": 10, "text.color": "#203248", "axes.labelcolor": "#293B51"})
    overview, axes = plt.subplots(2, 2, figsize=(10.6, 7.55), layout="constrained")
    overview.suptitle(f"{title}  ·  LR 1e−6", size=17, weight="bold")
    complete = True
    for (stage, label), pane in zip(STAGES.items(), axes.flat, strict=True):
        rows = [row for row in points if row["stage"] == stage]
        if not rows:
            pane.set_visible(False)
            complete = False
            continue
        scatter(pane, stage, rows, xlabel)
        figure, ax = plt.subplots(figsize=(5.8, 4.2), layout="constrained")
        scatter(ax, stage, rows, xlabel)
        figure.savefig(ROOT / f"{label.lower()}_effective_rank_lr1e6.svg")
        plt.close(figure)
    if complete:
        for extension in ("svg", "png"):
            overview.savefig(ROOT / f"four_domain_effective_rank_lr1e6.{extension}", dpi=180)
    plt.close(overview)


if __name__ == "__main__":
    main()
