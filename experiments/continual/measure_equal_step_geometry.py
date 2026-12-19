"""Direction-only Math->Science spectral probes at shared relative lengths.

Read saved weights without requantizing probes. Use FP64 smaller Gram
eigendecompositions; construct probe Grams from the exact quadratic in r.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time


class NumpySource:
    """Read FP32/BF16 safetensors values exactly without importing PyTorch."""
    def __init__(self, root):
        self.root=Path(root);self.headers={}
        index=self.root/'model.safetensors.index.json'
        if index.exists():
            self.weight_map=json.loads(index.read_text())['weight_map']
        else:
            header,_=self.header('model.safetensors')
            self.weight_map={key:'model.safetensors' for key in header if key!='__metadata__'}
        self.keys=set(self.weight_map)

    def header(self, filename):
        if filename not in self.headers:
            with (self.root/filename).open('rb') as f:
                size=int.from_bytes(f.read(8),'little')
                self.headers[filename]=(json.loads(f.read(size)),8+size)
        return self.headers[filename]

    def get(self, name):
        import numpy as np
        filename=self.weight_map[name];header,offset=self.header(filename);spec=header[name]
        dtype={'BF16':'<u2','F32':'<f4','F64':'<f8'}[spec['dtype']]
        count=math.prod(spec['shape']);start,end=spec['data_offsets']
        if end-start!=count*np.dtype(dtype).itemsize:raise ValueError('Invalid tensor byte count')
        with (self.root/filename).open('rb') as f:
            f.seek(offset+start);array=np.fromfile(f,dtype=dtype,count=count)
        if array.size!=count:raise ValueError('Truncated tensor data')
        if spec['dtype']=='BF16':array=(array.astype(np.uint32)<<16).view(np.float32)
        array=array.astype(np.float64).reshape(spec['shape'])
        if not np.isfinite(array).all():raise ValueError('Nonfinite checkpoint values')
        label={'BF16':'torch.bfloat16','F32':'torch.float32','F64':'torch.float64'}[spec['dtype']]
        return array,label


def basis_from(weight, singular, vectors, k):
    import numpy as np
    basis = vectors[:, :k] if weight.shape[0] <= weight.shape[1] else (weight @ vectors[:, :k]) / singular[:k]
    return np.linalg.qr(basis, mode="reduced")[0]


def spectral(gram, k, full=False):
    import numpy as np
    from scipy.linalg import eigh
    bounds = {} if full else dict(subset_by_index=(len(gram) - k - 1, len(gram) - 1))
    eig, vec = eigh(gram, driver="evr", check_finite=False, **bounds)
    scale = max(float(eig[-1]), 1e-300)
    if float(eig[0]) < -scale * 1e-10:
        raise ValueError("Negative Gram eigenvalue exceeds roundoff tolerance")
    s = np.sqrt(np.maximum(eig[::-1], 0))
    if s[k-1] <= s[0] * 1e-10:
        raise ValueError("Numerically zero singular value in protected subspace")
    gap = float((s[k-1] - s[k]) / s[k-1])
    return s, vec[:, ::-1], gap


def compare(s0, u0, s1, u1, k):
    import numpy as np
    # Residual form avoids subtracting two values near k for small rotations.
    cross = u0.T @ u1
    residual = u1 - u0 @ cross
    sins = np.clip(np.linalg.svd(residual, compute_uv=False), 0, 1)
    cosines = np.clip(np.linalg.svd(cross, compute_uv=False)[::-1], 0, 1)
    angles = np.degrees(np.arctan2(sins, cosines))
    return dict(D=float(np.linalg.norm(residual) / math.sqrt(k)),
                A=float(np.linalg.norm(s1[:k]-s0[:k]) / np.linalg.norm(s0[:k])),
                max_angle_deg=float(angles[0]), principal_angles_deg=angles.tolist())


def analyze(w, target, k, lengths):
    import numpy as np
    if w.shape != target.shape or w.ndim != 2 or not 0 < k < min(w.shape):
        raise ValueError("Invalid matrix shape or rank")
    delta = target - w
    base_energy = float(np.einsum("ij,ij->", w, w))
    delta_energy = float(np.einsum("ij,ij->", delta, delta))
    if not base_energy or not delta_energy:
        raise ValueError("A nonzero base and update are required to define a direction")
    actual_r = math.sqrt(delta_energy/base_energy)
    direction = delta / actual_r
    # Gram expansion works on the short side and keeps every null direction
    # on the long side when reconstructing the left singular vectors.
    short0, shortd = (w, direction) if w.shape[0] <= w.shape[1] else (w.T, direction.T)
    g0 = short0 @ short0.T
    gd = shortd @ shortd.T
    cross = short0 @ shortd.T
    cross = cross + cross.T
    s0, v0, gap0 = spectral(g0, k, full=True)
    u0 = basis_from(w, s0, v0, k)
    def probe(r, full=False):
        gram = g0 + r * cross + r*r * gd
        s, v, gap = spectral(gram, k, full)
        u = basis_from(w + r*direction, s, v, k)
        return s, dict(r=float(r), gap=gap, **compare(s0, u0, s, u, k))
    s1, actual = probe(actual_r, full=True)
    change = float(np.sum((s1-s0)**2))
    actual.update(nss=math.sqrt(change/base_energy), spectral_change_sq=change)
    probes = [probe(r)[1] for r in lengths]
    return dict(shape=list(w.shape), k=k, base_energy=base_energy, delta_energy=delta_energy,
                actual_r=actual_r, base_gap=gap0, actual=actual, probes=probes)


def describe(values):
    import numpy as np
    a = np.asarray(values)
    return dict(mean=float(np.mean(a)), rms=float(np.sqrt(np.mean(a*a))),
                median=float(np.median(a)), p95=float(np.quantile(a,.95)), max=float(np.max(a)))


def collect(manifest, output):
    rows = []
    for arm in manifest["models"]:
        selected = []
        for part in range(manifest["parts"]):
            path = output / f"{arm['id']}-part-{part}.jsonl"
            selected.extend(json.loads(line) for line in path.read_text().splitlines())
        if len(selected) != 252 or len({r["matrix"] for r in selected}) != 252:
            raise ValueError(f"Incomplete matrix coverage for {arm['id']}")
        rows.extend(selected)
    result_rows, actual_rows, matrix_rows = [], [], []
    for arm in manifest["models"]:
        selected = [row for row in rows if row["model"] == arm["id"]]
        expected = {r["matrix"] for r in selected}
        if any({r["matrix"] for r in rows if r["model"] == other["id"]} != expected for other in manifest["models"]):
            raise ValueError("Matrix lists differ across methods")
        for index, r in enumerate(manifest["lengths"]):
            for row in selected:
                probe = row["probes"][index]
                if probe["r"] != r or row["k"] != manifest["rank"]:
                    raise ValueError("Probe grid/rank mismatch")
                matrix_rows.append(dict(model=arm["id"], label=arm["label"], math_step=arm["math_step"],
                                        science_step=arm["science_step"], matrix=row["matrix"], r=r,
                                        D=probe["D"], A=probe["A"], max_angle_deg=probe["max_angle_deg"],
                                        base_gap=row["base_gap"], probe_gap=probe["gap"], actual_r=row["actual_r"]))
            probes = [row["probes"][index] for row in selected]
            result_rows.append(dict(model=arm["id"], label=arm["label"], math_step=arm["math_step"],
                                    science_step=arm["science_step"], r=r, matrix_count=252,
                                    **{f"{key}_{stat}": value for key in ("D", "A", "max_angle_deg")
                                       for stat, value in describe([p[key] for p in probes]).items()}))
        base = math.fsum(row["base_energy"] for row in selected)
        actual_rows.append(dict(model=arm["id"], label=arm["label"], math_step=arm["math_step"], science_step=arm["science_step"],
                                matrix_count=252, pooled_nss=math.sqrt(math.fsum(row["actual"]["spectral_change_sq"] for row in selected)/base),
                                mean_nss=math.fsum(row["actual"]["nss"] for row in selected)/252,
                                actual_relative_length=math.sqrt(math.fsum(row["delta_energy"] for row in selected)/base),
                                mean_D=math.fsum(row["actual"]["D"] for row in selected)/252,
                                mean_A=math.fsum(row["actual"]["A"] for row in selected)/252,
                                mean_max_angle_deg=math.fsum(row["actual"]["max_angle_deg"] for row in selected)/252,
                                global_max_angle_deg=max(row["actual"]["max_angle_deg"] for row in selected),
                                base_dtype=",".join(sorted({row["base_dtype"] for row in selected})),
                                target_dtype=",".join(sorted({row["target_dtype"] for row in selected}))))
    result = dict(manifest=manifest, aggregation="Arithmetic matrix means; RMS/median/p95/max also recorded. NSS pools squared spectral shifts and base energy.",
                  results=result_rows, actual=actual_rows, matrices=rows)
    (output / "results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    def csv_file(name, records):
        with (output / name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    csv_file("summary.csv",result_rows)
    csv_file("actual.csv",actual_rows)
    csv_file("per_matrix.csv",matrix_rows)
    for group in ("layer", "projection"):
        grouped = {}
        for row in matrix_rows:
            label=row["matrix"].split(".")[2 if group=="layer" else -2]
            grouped.setdefault((row["model"],row["r"],label),[]).append(row)
        csv_file(f"by_{group}.csv",[dict(model=model,r=r,**{group:label},matrix_count=len(entries),
                                         **{f"mean_{key}": math.fsum(e[key] for e in entries)/len(entries)
                                            for key in ("D","A","max_angle_deg")})
                                     for (model,r,label),entries in grouped.items()])
    print(json.dumps(dict(probes=result_rows,actual=actual_rows),indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--task",type=int);p.add_argument("--threads",type=int,default=1)
    args=p.parse_args();manifest=json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    if args.task is None:
        collect(manifest,args.output);return
    if args.threads < 1:p.error("threads must be positive")
    for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[variable]=str(args.threads)
    suffixes=tuple(f'{name}_proj.weight' for name in ('q','k','v','o','gate','up','down'))
    model_index,part=divmod(args.task,manifest["parts"])
    arm=manifest["models"][model_index]
    source,target=(NumpySource(Path(arm[key])) for key in ("base","target"))
    names=sorted(n for n in source.keys if n.endswith(suffixes))
    if len(names)!=252 or set(names)!={n for n in target.keys if n.endswith(suffixes)}:
        raise ValueError("Expected 252 matching projection matrices")
    path=args.output/f"{arm['id']}-part-{part}.jsonl"
    old=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done={row["matrix"] for row in old}
    if len(done)!=len(old) or not done.issubset(names[part::manifest["parts"]]):
        raise ValueError("Invalid resume records")
    with path.open("a") as f:
        for name in names[part::manifest["parts"]]:
            if name in done:continue
            start=time.monotonic()
            (w,dtype0),(t,dtype1)=source.get(name),target.get(name)
            row=dict(model=arm["id"],matrix=name,base_dtype=dtype0,target_dtype=dtype1,
                     base_sha256=hashlib.sha256(w.tobytes()).hexdigest(),
                     target_sha256=hashlib.sha256(t.tobytes()).hexdigest(),
                     **analyze(w,t,manifest["rank"],manifest["lengths"]))
            f.write(json.dumps(row,allow_nan=False)+"\n");f.flush()
            print(f"DONE {arm['id']} {name} seconds={time.monotonic()-start:.2f}",flush=True)


if __name__=="__main__":main()
