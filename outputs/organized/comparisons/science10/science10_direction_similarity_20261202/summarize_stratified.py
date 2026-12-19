"""Summarize the matched stratified check without dependencies on Slurm or PyTorch."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RANKS = (1, 8, 32, 64)
LAYERS = (0, 17, 35)
ARMS = ("grpo_lr1e6", "sdpo_lr1e6", "sst_lr1e5", "sdpo_lr1e5")
REFERENCES = ("science50", "math50")


def load():
    rows = [json.loads(line) for line in (ROOT / "stratified.jsonl").read_text().splitlines()]
    by_arm = {arm: {row["matrix"]: row for row in rows if row["arm"] == arm} for arm in ARMS}
    if len(rows) != 84 or any(len(group) != 21 for group in by_arm.values()):
        raise ValueError("The 84 unique matrix results are required")
    names = set(by_arm[ARMS[0]])
    if any(set(group) != names for group in by_arm.values()):
        raise ValueError("The arms must cover the same set of matrices")
    for layer in LAYERS:
        if sum(int(n.split(".")[2]) == layer for n in names) != 7:
            raise ValueError(f"Missing projection matrices in layer {layer}")
    return by_arm, names


def summary(rows):
    result = dict(cosine_mean=mean(row["cosine"] for row in rows))
    e1, e2 = (math.fsum(row[k] for row in rows) for k in ("src_energy", "ref_energy"))
    result.update(cosine_pooled=math.fsum(row["inner"] for row in rows)/math.sqrt(e1*e2),
                  norm10=math.sqrt(e1), norm_reference=math.sqrt(e2))
    for k in RANKS:
        for side in ("left", "right"):
            result[f"{side}_{k}"] = mean(row[f"{side}_overlap_{k}"] for row in rows)
        result[f"top_cosine_{k}"] = mean(row[f"top_cosine_{k}"] for row in rows)
        tk1, tk2 = (math.fsum(row[f"{side}_top_energy_{k}"] for row in rows) for side in ("src", "ref"))
        result[f"top_pooled_{k}"] = math.fsum(row[f"top_inner_{k}"] for row in rows)/math.sqrt(tk1*tk2)
        result[f"captured_{k}"] = math.fsum(row[f"captured_energy_{k}"] for row in rows)/e1
    return result


def write_table(name, rows):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    by_arm, names = load()
    update, weights, pairs = [], [], []
    for layer in ("all", *LAYERS):
        selected = sorted(n for n in names if layer == "all" or int(n.split(".")[2]) == layer)
        for arm in ARMS:
            rows = [by_arm[arm][n] for n in selected]
            for reference in REFERENCES:
                comparisons = [d for row in rows for d in row["comparisons"] if d["ref"] == reference]
                update.append(dict(arm=arm, reference=reference, layer=layer, n=len(rows),
                                   **summary(comparisons)))
            raw = [row["raw_weights"] for row in rows]
            weights.append(dict(arm=arm, layer=layer, n=len(rows),
                                **{key: mean(r[key] for r in raw) for key in raw[0]}))
        for reference in REFERENCES:
            indices = [{d["ref"]: d for d in by_arm[arm][n]["comparisons"]} for arm in ARMS[:2] for n in selected]
            grpo, sdpo = indices[:len(selected)], indices[len(selected):]
            for metric in ("cosine", *(f"{kind}_{k}" for kind in ("top_cosine", "left_overlap", "right_overlap")
                                        for k in RANKS)):
                delta = [s[reference][metric]-g[reference][metric] for g, s in zip(grpo, sdpo)]
                pairs.append(dict(reference=reference, layer=layer, metric=metric, n=len(delta),
                                  mean_sdpo_minus_grpo=mean(delta), sdpo_wins=sum(d > 0 for d in delta)))
    write_table("stratified_update_summary.csv", update)
    write_table("stratified_weight_summary.csv", weights)
    write_table("stratified_paired_comparison.csv", pairs)


if __name__ == "__main__":
    main()
