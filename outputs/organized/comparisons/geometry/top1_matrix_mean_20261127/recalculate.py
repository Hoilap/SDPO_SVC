"""Recalculate equal-weight matrix Top-1% norm ratios from local evidence."""
import csv
import hashlib
import json
import math
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
BASE = "/share/home/dengkn/model/Qwen3-4B-Instruct-2507"
EXPECTED = {
    f"model.layers.{layer}.{module}.{proj}_proj.weight"
    for layer in range(36)
    for module, projections in [("self_attn", "q k v o"), ("mlp", "gate up down")]
    for proj in projections.split()
}


def spectrum_rows(data):
    assert data["base"] == BASE and data["method"] == "exact_fp32_svdvals"
    rows = []
    for name, record in data["matrices"].items():
        values = record["singular_values"]
        rank = min(record["shape"])
        assert len(values) == record["rank_slots"] == rank
        assert all(math.isfinite(v) and v >= 0 for v in values)
        assert all(a >= b for a, b in zip(values, values[1:]))
        k = (rank + 99) // 100
        total = math.fsum(v * v for v in values)
        top = math.fsum(v * v for v in values[:k])
        assert math.isclose(total, record["delta_norm"] ** 2, rel_tol=1e-12)
        rows.append(dict(matrix=name, rank_slots=rank, top_slots=k, T_i=top, D_i=total))
    return rows


def csv_rows(path, job):
    rows = []
    for record in csv.DictReader(path.open()):
        if record["job"] != str(job):
            continue
        assert int(record["matrix_count"]) == 1
        top = float(record["top1pct_norm"]) ** 2
        total = float(record["delta_frobenius_norm"]) ** 2
        assert math.isclose(top / total, float(record["top1pct_energy_fraction"]), rel_tol=1e-12)
        rank = 1024 if ".k_proj." in record["matrix"] or ".v_proj." in record["matrix"] else 2560
        rows.append(dict(matrix=record["matrix"], rank_slots=rank,
                         top_slots=(rank + 99) // 100, T_i=top, D_i=total))
    return rows


def main():
    requested = [
        ("GRPO 1e-6", "668499", 50), ("GRPO 1e-5", "668025", 50),
        ("GRPO 1e-5", "122088", 93),
        *[("Dense JS SDPO 1e-5", "668901", step) for step in (10, 20, 30, 40, 50)],
        ("Dense JS SDPO 1e-5", "579948", 93),
        ("Dense JS SDPO 1e-5", "668980", 50), ("Dense JS SDPO 1e-5", "668978", 10),
        *[("Dense JS SDPO 1e-6", "669355", step) for step in (10, 20, 30, 40, 50)],
        ("Seq JS SDPO", "623736", 93), ("Seq JS SDPO", "675297", 50),
        ("OPSD", "667321", 93), ("SDPO weight normalization", "668478", 50),
        ("SDPO SST", "674031", 50), ("SDPO gradient rescale 1.1", "673997", 50),
        ("SDPO gradient rescale 1.1", "674056", 10),
    ]
    available = {}
    archive = REPO / "outputs/job_668499_analysis/results.tar.gz"
    with tarfile.open(archive) as stream:
        available[("668499", 50)] = (spectrum_rows(json.load(stream.extractfile("delta_spectrum.json"))),
                               str(archive.relative_to(REPO)) + "::delta_spectrum.json")
    path = REPO / "outputs/grpo668025_svd_step50_20261115/delta_spectrum.json"
    available[("668025", 50)] = (spectrum_rows(json.loads(path.read_text())), str(path.relative_to(REPO)))
    for job, folder in [(668980, "math_668980_668978_geometry_20261119"),
                        (668978, "math_668980_668978_geometry_20261119"),
                        (674031, "math_674031_geometry")]:
        path = REPO / "outputs" / folder / "metrics_by_matrix.csv"
        available[(str(job), 10 if job == 668978 else 50)] = (csv_rows(path, job), str(path.relative_to(REPO)))
    provenance = {}
    for remote_path in (ROOT / "remote_energies.json", ROOT / "seq675297_energies.json"):
        if not remote_path.is_file():
            continue
        remote = json.loads(remote_path.read_text())
        assert remote['base'] == BASE
        for row in remote['results']:
            assert row['base'] == BASE
            key = (row['job'], row['step'])
            assert key not in available
            available[key] = (row['matrices'], str(remote_path.relative_to(REPO)))
            provenance[key] = row
    seq_path = ROOT / "seq675297_delta_spectrum.json"
    if seq_path.is_file():
        seq_data = json.loads(seq_path.read_text())
        available[("675297", 50)] = (spectrum_rows(seq_data), str(seq_path.relative_to(REPO)))
        provenance[("675297", 50)] = seq_data
    submission_path = ROOT / 'analysis_submission.json'
    analysis = json.loads(submission_path.read_text()) if submission_path.is_file() else {}
    summaries, matrices = [], []
    for experiment, job, step in requested:
        identity = dict(experiment=experiment, job=job, step=step)
        key = (job, step)
        if key not in available:
            status = ("analysis_" + analysis.get('state', 'submitted').lower()
                      if job == '675297' and analysis else "missing_per_matrix_data")
            summaries.append(dict(**identity, status=status))
            continue
        rows, source = available[key]
        assert len(rows) == len(EXPECTED) == 252
        assert {r["matrix"] for r in rows} == EXPECTED
        for row in rows:
            assert math.isfinite(row["T_i"]) and math.isfinite(row["D_i"])
            assert 0 <= row["T_i"] <= row["D_i"]
            row["R_i"] = math.sqrt(row["T_i"] / row["D_i"]) if row["D_i"] else 0.0
            matrices.append(dict(**identity, **row, source=source))
        mean = math.fsum(r["R_i"] for r in rows) / len(rows)
        pooled = math.sqrt(math.fsum(r["T_i"] for r in rows) / math.fsum(r["D_i"] for r in rows))
        source_file = REPO / source.split("::")[0]
        summaries.append(dict(**identity, status="computed", matrix_count=len(rows),
                              R_Top_mean=mean, R_Top_pooled=pooled,
                              zero_energy_matrices=sum(r["D_i"] == 0 for r in rows),
                              trained=provenance.get(key, {}).get('trained', ''),
                              storage_dtype=provenance.get(key, {}).get('storage_dtype', ''),
                              source=source, source_sha256=hashlib.sha256(source_file.read_bytes()).hexdigest()))
    for name, rows in [("summary.csv", summaries), ("per_matrix.csv", matrices)]:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (ROOT / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (ROOT / "results.json").write_text(json.dumps(dict(
        definition="R_Top_mean = mean_i sqrt(T_i/D_i); T_i is the sum of the largest ceil(rank_i/100) squared update singular values; D_i is the full spectrum squared sum.",
        base=BASE, stage="Math", scope="36 layers x 7 Attention/MLP projections",
        zero_energy_convention="R_i=0 for D_i=0; no such matrices in computed results",
        connection_status="manager connected; per-matrix update energies retrieved and validated",
        final_checkpoint_analysis=analysis,
        computed_checkpoints=sum(row['status'] == 'computed' for row in summaries),
        requested_checkpoints=len(requested),
        results=summaries), indent=2) + "\n")
    for row in summaries:
        print(row["job"] or "unknown", row["step"], row.get("R_Top_mean", row["status"]))


if __name__ == "__main__":
    main()
