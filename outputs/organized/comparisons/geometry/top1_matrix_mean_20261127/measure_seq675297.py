"""Exact FP32 update spectra for job 675297's Math50 HF export."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent
REPO = Path('/share/home/dengkn/SDPO_SVC')
STUDY = REPO / 'outputs/seq_js_sdpo_m50_s50_20261122/sdpo'
BASE = Path('/share/home/dengkn/model/Qwen3-4B-Instruct-2507')
TRAINED = STUDY / 'hf_models/01-math-raw'
PARTS = 16
NAMES = sorted(f'model.layers.{i}.{module}.{proj}_proj.weight'
               for i in range(36)
               for module, projections in [('self_attn', 'q k v o'), ('mlp', 'gate up down')]
               for proj in projections.split())


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, allow_nan=False) + '\n')
    temporary.replace(path)


def preflight():
    lineage = read(STUDY / 'provenance.json')
    assert lineage['job_id'] == '675297'
    assert lineage['plan']['stages']['math']['initial_model'] == str(BASE)
    assert read(STUDY / 'math_export_complete.json') == dict(model=str(TRAINED), step=50)
    maps = [read(root / 'model.safetensors.index.json')['weight_map'] for root in (BASE, TRAINED)]
    suffixes = tuple(f'.{p}_proj.weight' for p in 'q k v o gate up down'.split())
    for mapping in maps:
        assert {n for n in mapping if n.endswith(suffixes)} == set(NAMES)
    return maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=int)
    parser.add_argument('--collect', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    maps = preflight()
    if args.preflight:
        print('PREFLIGHT PASSED: job 675297, Math50 raw, same base, 252 projections', flush=True)
        return
    if args.collect:
        spectra = {}
        storage = {}
        for part in range(PARTS):
            data = read(ROOT / f'seq675297_part_{part:02}.json')
            assert data['base'] == str(BASE) and data['trained'] == str(TRAINED)
            assert sorted(data['matrices']) == NAMES[part::PARTS]
            assert not spectra.keys() & data['matrices'].keys()
            spectra.update(data['matrices'])
            storage.update(data['storage'])
        assert len(spectra) == len(NAMES) == 252
        output = dict(base=str(BASE), trained=str(TRAINED), method='exact_fp32_svdvals',
                      training_job='675297', step=50, storage_dtype=sorted(set(storage.values())),
                      implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      matrices=spectra)
        write(ROOT / 'seq675297_delta_spectrum.json', output)
        print('COLLECTED: 252 matrices', flush=True)
        return
    assert args.part is not None and 0 <= args.part < PARTS
    threads = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    spectra, storage = {}, {}
    for name in NAMES[args.part::PARTS]:
        weights = []
        for root, mapping in zip((BASE, TRAINED), maps):
            with safe_open(root / mapping[name], framework='pt', device='cpu') as handle:
                weight = handle.get_tensor(name)
                if root == TRAINED:
                    storage[name] = str(weight.dtype)
                weights.append(weight.float())
        assert weights[0].shape == weights[1].shape and weights[0].ndim == 2
        delta = weights[1] - weights[0]
        singular = torch.linalg.svdvals(delta)
        values = singular.tolist()
        total = math.fsum(s*s for s in values)
        direct = torch.linalg.vector_norm(delta.double()).item()
        assert math.isclose(math.sqrt(total), direct, rel_tol=1e-5, abs_tol=1e-12)
        assert all(math.isfinite(v) and v >= 0 for v in values)
        assert all(a >= b for a, b in zip(values, values[1:]))
        spectra[name] = dict(shape=list(delta.shape), rank_slots=len(values),
                             singular_values=values, delta_norm=math.sqrt(total),
                             direct_delta_norm=direct)
        print(f'part={args.part} {len(spectra)}/{len(NAMES[args.part::PARTS])} {name}', flush=True)
    write(ROOT / f'seq675297_part_{args.part:02}.json',
          dict(base=str(BASE), trained=str(TRAINED), matrices=spectra, storage=storage))


if __name__ == '__main__':
    main()
