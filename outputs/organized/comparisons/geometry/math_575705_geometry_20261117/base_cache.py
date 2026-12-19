"""Content-validated, atomic FP64 base spectrum/subspace cache."""
import hashlib
import json
import os
from pathlib import Path
import torch


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class BaseCache:
    def __init__(self, root, base, shards, names, rank):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.rank = rank
        self.identity = dict(format_version=1, base=str(base.resolve()), rank=rank,
            dtype='float64', method='smaller_gram_eigh_qr',
            decomposition_sha256=digest(Path(__file__).with_name('measure_weight_geometry.py')),
            shards={n: digest(base / n) for n in sorted(shards)}, matrices=names)
        path = self.root / 'manifest.json'
        if path.exists():
            if json.loads(path.read_text()) != self.identity:
                raise ValueError('Base cache identity mismatch')
        else:
            tmp = path.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(self.identity, indent=2) + '\n')
            tmp.replace(path)

    def get(self, name, weight, decompose):
        path = self.root / (name + '.pt')
        if path.exists():
            row = torch.load(path, map_location=weight.device, weights_only=True)
            assert row['matrix'] == name and row['shape'] == list(weight.shape)
            assert row['singular'].dtype == row['basis'].dtype == torch.float64
            assert row['basis'].shape == (weight.shape[0], self.rank)
            print('BASE CACHE HIT ' + name, flush=True)
            return row['singular'], row['basis'], row['gap']
        singular, basis, gap = decompose(weight, self.rank)
        row = dict(matrix=name, shape=list(weight.shape), singular=singular.cpu().contiguous(),
                   basis=basis.cpu().contiguous(), gap=gap)
        tmp = path.with_suffix(f'.{os.getpid()}.tmp')
        torch.save(row, tmp)
        tmp.replace(path)
        print('BASE CACHE SAVED ' + name, flush=True)
        return singular, basis, gap
