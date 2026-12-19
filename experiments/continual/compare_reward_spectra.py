"""Compare cumulative Math weight-update spectra for dense and sequence JS rewards."""

import argparse
import json
import math
from pathlib import Path


PROJECTIONS = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    "gate_proj.weight", "up_proj.weight", "down_proj.weight",
)


def metrics(rows, names):
    total = tail = top10 = top64 = active_tail = 0.0
    for name in names:
        row = rows[name]
        values = row["singular_values"]
        slots = row["rank_slots"]
        assert len(values) == slots and all(math.isfinite(x) and x >= 0 for x in values)
        assert all(a >= b for a, b in zip(values, values[1:])), name
        tail_slots = max(1, math.floor(slots / 2))
        assert row["tail_slots"] == tail_slots, name
        energy = [x * x for x in values]
        total += math.fsum(energy)
        tail += math.fsum(energy[-tail_slots:])
        top10 += math.fsum(energy[:max(1, math.ceil(slots * 0.1))])
        active_slots = min(64, slots)
        top64 += math.fsum(energy[:active_slots])
        active_tail += math.fsum(energy[active_slots - max(1, active_slots // 2):active_slots])
    return dict(update_norm=math.sqrt(total), head50_energy_pct=100 * (total - tail) / total if total else 0,
                tail50_energy_pct=100 * tail / total if total else 0,
                tail50_norm=math.sqrt(tail), top10_energy_pct=100 * top10 / total if total else 0,
                top64_energy_pct=100 * top64 / total if total else 0,
                active_head_energy_pct=100 * (top64 - active_tail) / top64 if top64 else 0,
                active_tail_energy_pct=100 * active_tail / top64 if top64 else 0,
                active_tail_norm=math.sqrt(active_tail))


def compare(dense, sequence):
    assert dense["method"] == sequence["method"] == "exact_fp32_svdvals"
    assert dense["tail_fraction"] == sequence["tail_fraction"] == 0.5
    assert Path(dense["base"]).resolve() == Path(sequence["base"]).resolve()
    left, right = dense["matrices"], sequence["matrices"]
    assert left.keys() == right.keys() and left, "Projection matrices differ"
    for name in left:
        assert left[name]["shape"] == right[name]["shape"], name
        assert left[name]["rank_slots"] == right[name]["rank_slots"], name
    names = sorted(left)
    groups = {}
    for suffix in PROJECTIONS:
        members = [name for name in names if name.endswith(suffix)]
        if members:
            groups[suffix.removesuffix(".weight")] = dict(
                dense=metrics(left, members), sequence=metrics(right, members))
    assert sum(len([name for name in names if name.endswith(s)]) for s in PROJECTIONS) == len(names)
    return dict(base=dense["base"], dense_model=dense["trained"],
                sequence_model=sequence["trained"], matrix_count=len(names),
                definition="Full spectrum: top/bottom 50% slots per matrix. Active spectrum: top/bottom halves of the first min(64, rank_slots) slots. Energy is sum(sigma^2).",
                aggregate=dict(dense=metrics(left, names), sequence=metrics(right, names)),
                projections=groups)


def markdown(result):
    dense = result["aggregate"]["dense"]
    sequence = result["aggregate"]["sequence"]
    pct = lambda n: f"{n:.4f}%"
    num = lambda n: f"{n:.6g}"
    lines = ["# Dense vs sequence JS: Math parameter-update spectrum", "",
             "Both updates are measured against the same starting model. For each projection matrix,",
             "the top/bottom halves are split by singular-value rank. Percentages use squared Frobenius",
             "norm (sum of squared singular values), so head + tail = 100%. The active spectrum",
             "splits the first 64 singular slots in each matrix into top 32 and bottom 32.", "",
             "| Metric | Dense JS | Sequence JS |", "|---|---:|---:|",
             f"| Full update norm | {num(dense['update_norm'])} | {num(sequence['update_norm'])} |",
             f"| Top 10% energy | {pct(dense['top10_energy_pct'])} | {pct(sequence['top10_energy_pct'])} |",
             f"| Top 64 singular slots energy | {pct(dense['top64_energy_pct'])} | {pct(sequence['top64_energy_pct'])} |",
             f"| Top 50% energy | {pct(dense['head50_energy_pct'])} | {pct(sequence['head50_energy_pct'])} |",
             f"| Bottom 50% energy | {pct(dense['tail50_energy_pct'])} | {pct(sequence['tail50_energy_pct'])} |",
             f"| Bottom 50% absolute norm | {num(dense['tail50_norm'])} | {num(sequence['tail50_norm'])} |",
             f"| Active top 32 energy (within top 64) | {pct(dense['active_head_energy_pct'])} | {pct(sequence['active_head_energy_pct'])} |",
             f"| Active bottom 32 energy (within top 64) | {pct(dense['active_tail_energy_pct'])} | {pct(sequence['active_tail_energy_pct'])} |",
             f"| Active bottom 32 absolute norm | {num(dense['active_tail_norm'])} | {num(sequence['active_tail_norm'])} |",
             "", "## By projection type", "",
             "| Projection | Dense full tail 50% | Sequence full tail 50% | Dense active tail 32/64 | Sequence active tail 32/64 |",
             "|---|---:|---:|---:|---:|"]
    for name, values in result["projections"].items():
        a, b = values["dense"], values["sequence"]
        lines.append(f"| {name} | {pct(a['tail50_energy_pct'])} | {pct(b['tail50_energy_pct'])} | "
                     f"{pct(a['active_tail_energy_pct'])} | {pct(b['active_tail_energy_pct'])} |")
    lines += ["", "Relative tail energy and absolute tail norm answer different questions; compare both.",
              "These are cumulative final weight changes, not individual optimizer steps or gradients.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", type=Path, required=True)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()
    result = compare(json.loads(args.dense.read_text()), json.loads(args.sequence.read_text()))
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n")
    args.output_md.write_text(markdown(result))


if __name__ == "__main__":
    main()
