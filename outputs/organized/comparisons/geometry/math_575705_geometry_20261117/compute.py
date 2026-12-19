"""Exact update spectrum and weight geometry for the budget-matched Math checkpoint."""
import argparse
import csv
import json
import math
from pathlib import Path
import time
from base_cache import BaseCache
import torch
from measure_delta_spectrum import spectrum_metrics
from measure_weight_geometry import decompose, compare, aggregate
from summarize_checkpoint_svd import summarize_rows
from verl.model_merger.svc import DEFAULT_WEIGHT_SUFFIXES, TensorSource

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
p.add_argument('--step', type=int, default=93)
p.add_argument('--device', default='cpu')
p.add_argument('--threads', type=int, default=16)
p.add_argument('--base-cache', type=Path, required=True)
p.add_argument('--base', type=Path, default=Path('/share/home/dengkn/model/Qwen3-4B-Instruct-2507'))
p.add_argument('--trained', type=Path, default=Path('/share/home/dengkn/SDPO_SVC/outputs/math_science_lr_budget_c/study-20261024/runs/575705/hf_models/01-math'))
a = p.parse_args()
base_path, trained_path = a.base, a.trained
base, trained = TensorSource(base_path), TensorSource(trained_path)
names = sorted(n for n in base.keys if n.endswith(DEFAULT_WEIGHT_SUFFIXES))
assert names and set(names) == {n for n in trained.keys if n.endswith(DEFAULT_WEIGHT_SUFFIXES)}
out = a.root
out.mkdir(parents=True, exist_ok=True)
metadata = dict(base=str(base_path), trained=str(trained_path), step=a.step, rank=64,
                device=a.device, delta_method='exact_fp32_svdvals', geometry_method='fp64_smaller_gram_eigh',
                matrix_names=names, torch_version=str(torch.__version__))
meta = out / 'metadata.json'
if meta.exists():
    assert json.loads(meta.read_text()) == metadata
meta.write_text(json.dumps(metadata, indent=2) + '\n')
record_path = out / 'matrices.jsonl'
records = [json.loads(line) for line in record_path.read_text().splitlines()] if record_path.exists() else []
done = {r['matrix'] for r in records}
assert len(done) == len(records)
torch.set_num_threads(a.threads)
cache = BaseCache(a.base_cache, base_path, base.shard_names, names, rank=64)
start = time.monotonic()
with torch.no_grad(), record_path.open('a') as stream:
    for i, name in enumerate(names):
        if name in done:
            continue
        w0 = base.get_tensor(name).to(a.device, torch.float32)
        w1 = trained.get_tensor(name).to(a.device, torch.float32)
        assert w0.shape == w1.shape
        spectrum = spectrum_metrics(w1 - w0)
        s0, u0, gap0 = cache.get(name, w0, decompose)
        s1, u1, gap1 = decompose(w1, 64)
        geometry = dict(matrix=name, base_relative_gap_at_r=gap0, trained_relative_gap_at_r=gap1,
                        **compare(s0, u0, s1, u1))
        row = dict(matrix=name, spectrum=spectrum, geometry=geometry)
        stream.write(json.dumps(row) + '\n')
        stream.flush()
        records.append(row)
        print(f'step={a.step} {i+1}/{len(names)} {name} elapsed={time.monotonic()-start:.1f}s', flush=True)
        del w0, w1, s0, s1, u0, u1
assert len(records) == len(names)
spectra = {r['matrix']: r['spectrum'] for r in records}
geometry = {r['matrix']: r['geometry'] for r in records}
summary = summarize_rows(spectra, geometry)
summary['mean_matrix_nss'] = aggregate(list(geometry.values()))['per_matrix_nss']['mean']
assert all(math.isfinite(v) for v in summary.values())
result = dict(metadata=metadata, aggregate=summary)
(out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(summary, indent=2), flush=True)
