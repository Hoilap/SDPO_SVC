"""Read stage spectra on manager and emit compact, validated comparison data."""
import json
import math
from pathlib import Path
import subprocess
import sys
import time

root = Path("/share/home/dengkn/SDPO_SVC/outputs/reward_granularity/grpo122088_sdpo579948_stage_spectra")
manifest = json.loads((root / "manifest.json").read_text())
tasks = manifest["tasks"]
for _ in range(80):
    statuses = []
    completed = 0
    for index, task in enumerate(tasks):
        marker = root / (task["key"] + "_complete.json")
        if marker.exists():
            completed += 1
            statuses.append(task["key"] + ": done")
        else:
            log = root / f"667331_{index}.out"
            count = log.read_text().count(": tail_norm=") if log.exists() else 0
            statuses.append(task["key"] + f": {count}/252")
    print(" | ".join(statuses), file=sys.stderr, flush=True)
    if completed == len(tasks):
        break
    accounting = subprocess.check_output([
        "sacct", "-j", "667331", "--noheader", "--format=JobID,State", "-P"
    ], text=True)
    if any(state in accounting for state in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "NODE_FAIL")):
        raise RuntimeError("Analysis failure: " + accounting)
    time.sleep(30)
else:
    raise TimeoutError("Stage analysis results are not all ready")

results = []
shapes = None
for task in tasks:
    data = json.loads((root / "spectra" / (task["key"] + ".json")).read_text())
    assert data["method"] == "exact_fp32_svdvals"
    assert data["tail_fraction"] == 0.5
    assert data["base"] == task["base"] and data["trained"] == task["trained"]
    current_shapes = {name: row["shape"] for name, row in data["matrices"].items()}
    assert len(current_shapes) == 252
    assert shapes is None or shapes == current_shapes
    shapes = current_shapes
    rows = list(data["matrices"].values())
    for row in rows:
        values = row["singular_values"]
        assert len(values) == row["rank_slots"]
        assert all(math.isfinite(v) and v >= 0 for v in values)
        assert all(a >= b for a, b in zip(values, values[1:]))
    total = math.fsum(value * value for row in rows for value in row["singular_values"])
    tail50 = math.fsum(
        value * value for row in rows
        for value in row["singular_values"][-(row["rank_slots"] // 2):])
    assert math.isclose(math.sqrt(total), data["aggregate"]["delta_norm"], rel_tol=1e-9)
    assert math.isclose(math.sqrt(tail50), data["aggregate"]["tail_norm"], rel_tol=1e-9)
    curve = []
    for k in range(101):
        energy = 0.0
        for row in rows:
            values = row["singular_values"]
            count = len(values) * k // 100
            if count:
                energy += math.fsum(v * v for v in values[-count:])
        curve.append(100 * energy / total)
    assert abs(curve[0]) < 1e-9 and abs(curve[-1] - 100) < 1e-9
    assert all(b >= a for a, b in zip(curve, curve[1:]))
    results.append(dict(**task, total_norm=math.sqrt(total), bottom50_norm=math.sqrt(tail50),
                        bottom50_energy_fraction=tail50/total,
                        bottom50_energy_pct=100*tail50/total,
                        bottom10_norm=math.sqrt(total*curve[10]/100),
                        bottom10_energy_pct=curve[10], tail_energy_pct_curve=curve))
print(json.dumps(dict(analysis_job_id=667331, definition=manifest["definition"],
                      methods=manifest["methods"], matrix_count=252,
                      k_percent=list(range(101)), results=results)))
