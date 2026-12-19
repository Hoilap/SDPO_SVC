"""Measure full update cosines for matched Science and Math projections on CPU."""
import csv
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "science10_direction_similarity_20261202"))
from measure_parallel import ActorSource, NumpySource, SUFFIXES, energy


def one(method, name, paths, sources):
    values, metadata = {}, {}
    for path, source in sources.items():
        x, dtype = source.get(name)
        values[path] = x
        metadata[path] = (dtype, hashlib.sha256(memoryview(x).cast("B")).hexdigest())
    if len({x.shape for x in values.values()}) != 1:
        raise ValueError((method, name, "inconsistent shapes"))
    v = {key: values[path] for key, path in paths.items()}
    src = v["science10"] - v["science10_base"]
    a = energy(src)
    rows = []
    for ref, start in [("science50", "science50_base"), ("math50", "base")]:
        delta = v[ref] - v[start]
        b = energy(delta)
        inner = float(np.einsum("ij,ij->", src, delta))
        cosine = inner / math.sqrt(a * b)
        if not math.isfinite(cosine) or abs(cosine) > 1 + 1e-10:
            raise ValueError((method, name, ref, cosine))
        rows.append(dict(method=method, matrix=name, reference=ref, src_energy=a,
                         ref_energy=b, inner=inner, cosine=cosine))
    return rows, metadata


def summarize(rows):
    def total(k):
        return math.fsum(x[k] for x in rows)
    a, b = total("src_energy"), total("ref_energy")
    return dict(matrix_count=len(rows), science10_norm=math.sqrt(a),
                reference_norm=math.sqrt(b), cosine_mean=total("cosine") / len(rows),
                cosine_pooled=total("inner") / math.sqrt(a * b))


def measure(method, paths, base, names, workers):
    sources = {paths["base"]: base}
    for path in paths.values():
        if path not in sources:
            p = Path(path)
            sources[path] = ActorSource(p) if p.name == "actor" else NumpySource(p)
        if sorted(n for n in sources[path].keys if n.endswith(SUFFIXES)) != names:
            raise ValueError(f"{path}: inconsistent projections")
    metadata = {p: [] for p in sources}
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(lambda n: one(method, n, paths, sources), names)
        for i, (pair, info) in enumerate(results, 1):
            rows.extend(pair)
            for p, data in info.items():
                metadata[p].append(data)
            if i % 63 == 0:
                print(method, i, "/", len(names), flush=True)
    provenance = {}
    for key, path in paths.items():
        records = metadata[path]
        digests = "".join(h for _, h in records).encode("ascii")
        provenance[key] = dict(path=path, dtype=sorted({d for d, _ in records}),
                               projections_sha256=hashlib.sha256(digests).hexdigest())
    return rows, provenance


def main():
    import torch.distributed.tensor
    torch.set_num_threads(1)
    cfg = json.loads((ROOT / "paths.json").read_text())
    workers = min(24, int(os.getenv("SLURM_CPUS_PER_TASK", "4")), len(os.sched_getaffinity(0)))
    print("CPU workers", workers, flush=True)
    base = NumpySource(cfg["base"])
    names = sorted(n for n in base.keys if n.endswith(SUFFIXES))
    if len(names) != 252 or any(sum(n.startswith(f"model.layers.{i}.") for n in names) != 7
                                for i in range(36)):
        raise ValueError("Expected 36 layers x 7 projections")
    summary, sampled = {}, {}
    provenance = dict(job_id=os.getenv("SLURM_JOB_ID"), names=names, inputs={})
    with (ROOT / "per_matrix.csv.tmp").open("w", newline="") as f:
        writer = None
        for method, paths in cfg["methods"].items():
            print("Loading", method, flush=True)
            rows, info = measure(method, dict(paths, base=cfg["base"]), base, names, workers)
            provenance["inputs"][method] = info
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            summary[method], sampled[method] = {}, {}
            for ref in ("science50", "math50"):
                selected = [r for r in rows if r["reference"] == ref]
                summary[method][ref] = summarize(selected)
                sampled[method][ref] = summarize([r for r in selected
                                                 if int(r["matrix"].split(".")[2]) in (0, 17, 35)])
            print(method, summary[method], flush=True)
    (ROOT / "per_matrix.csv.tmp").replace(ROOT / "per_matrix.csv")
    for key, data in [("summary", summary), ("provenance", provenance), ("sample21", sampled)]:
        (ROOT / (key + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
