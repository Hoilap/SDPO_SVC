"""Verify raw results, then produce a common comparison table for completed jobs."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = {
    "grpo_lr1e6": "GRPO 1e-6",
    "sdpo_lr1e6": "Dense JS SDPO 1e-6",
    "sdpo_lr1e5": "Dense JS SDPO 1e-5",
    "sst_lr1e5": "SST 1e-5",
    "sequence_js": "Sequence JS 1e-6",
    "negative_hint": "Negative-Hint 1e-6",
    "abs_advantage": "abs_advantage 1e-6",
    "rlcsd_lr1e6": "RL-CSD 1e-6",
    "tail_adamw_g1p1": "TailAdamW γ=1.1，1e-5",
}
REFS = ("science50", "math50")


def check(directory):
    def read(name):
        return json.loads((directory / (name + ".json")).read_text())
    cfg, summary, sample, prov = map(read, ["paths", "summary", "sample21", "provenance"])
    names = set(prov["names"])
    methods = set(cfg["methods"])
    if len(names) != 252 or methods != set(summary) or methods != set(prov["inputs"]):
        raise ValueError(f"Incomplete inputs in {directory}")
    with (directory / "per_matrix.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 504 * len(methods):
        raise ValueError("Unexpected row count")
    for method in methods:
        for k, p in dict(cfg["methods"][method], base=cfg["base"]).items():
            if prov["inputs"][method][k]["path"] != p:
                raise ValueError((method, k, p))
        for ref in REFS:
            selected = [r for r in rows if (r["method"], r["reference"]) == (method, ref)]
            if len(selected) != 252 or {r["matrix"] for r in selected} != names:
                raise ValueError((method, ref, "projection mismatch"))
            for r in selected:
                a, b, inner, cosine = (float(r[k]) for k in ("src_energy", "ref_energy", "inner", "cosine"))
                if not math.isclose(inner / math.sqrt(a*b), cosine, abs_tol=1e-12):
                    raise ValueError((method, ref, r["matrix"]))
            subset = [r for r in selected if int(r["matrix"].split(".")[2]) in (0, 17, 35)]
            for group, report, size in [(selected, summary, 252), (subset, sample, 21)]:
                def total(key):
                    return math.fsum(float(r[key]) for r in group)
                a, b = math.sqrt(total("src_energy")), math.sqrt(total("ref_energy"))
                stats = dict(matrix_count=size, science10_norm=a, reference_norm=b,
                             cosine_mean=total("cosine") / size, cosine_pooled=total("inner") / (a*b))
                for k, v in stats.items():
                    if len(group) != size or not math.isclose(report[method][ref][k], v, abs_tol=1e-12):
                        raise ValueError((method, ref, size, k))
    print("Verified", prov["job_id"], len(rows), "rows")
    return summary


def main():
    results = check(ROOT)
    if (ROOT / "rlcsd/summary.json").exists():
        results.update(check(ROOT / "rlcsd"))
    rows = []
    md = ["# Science-10 更新方向比较", "",
          "每组使用 36 层共 252 个投影矩阵。整体余弦先拼接更新再计算，均值为各矩阵余弦的算术平均。", "",
          "| 方法 | 对 Science-50 整体余弦 | 对 Science-50 均值 | 对 Math-50 整体余弦 | 对 Math-50 均值 | Science-10 范数 | Science-50 范数 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for method, label in LABELS.items():
        if method not in results:
            continue
        s, m = (results[method][ref] for ref in REFS)
        for ref in REFS:
            rows.append(dict(method=method, reference=ref, matrix_scope="36x7",
                             math_start_steps="10/50" if method == "tail_adamw_g1p1" else "50/50",
                             **results[method][ref]))
        numbers = [s["cosine_pooled"], s["cosine_mean"], m["cosine_pooled"], m["cosine_mean"],
                   s["science10_norm"], s["reference_norm"]]
        md.append("| " + label + " | " + " | ".join(f"{x:.4f}" for x in numbers) + " |")
    md.extend(["", "TailAdamW 的短链从 Math-10 出发，长链从 Math-50 出发。其他组均从各自的 Math-50 出发。部分短链为独立重跑，方向相似度不能直接解释为任务成绩。", ""])
    with (ROOT / "horizontal_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "横向比较.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
