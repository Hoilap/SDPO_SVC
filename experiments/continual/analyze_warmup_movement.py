"""CPU-only, chunked endpoint displacement analysis of the warmup pilot.

This measures saved model endpoints, not optimizer path length or causality.
"""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import re
import struct
import time


class BufferedTensorFile:
    """Read safetensors in large buffers rather than faulting mmap pages on GPFS."""

    def __init__(self, path, torch):
        self.torch = torch
        self.file = Path(path).open('rb', buffering=0)
        header_size = struct.unpack('<Q', self.file.read(8))[0]
        assert 0 < header_size < 100_000_000
        self.header = json.loads(self.file.read(header_size))
        self.data_start = 8 + header_size

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()

    def keys(self):
        return self.header.keys() - {'__metadata__'}

    def get_slice(self, key):
        parent = self
        info = self.header[key]
        dtype = {'BF16': self.torch.bfloat16, 'F16': self.torch.float16,
                 'F32': self.torch.float32, 'F64': self.torch.float64}[info['dtype']]
        size = self.torch.empty((), dtype=dtype).element_size()
        shape = info['shape']
        assert (info['data_offsets'][1]-info['data_offsets'][0]) == math.prod(shape)*size

        class Slice:
            def get_shape(self):
                return shape

            def __getitem__(self, index):
                start, stop, step = index.indices(shape[0])
                assert step == 1
                row_size = math.prod(shape[1:])
                nbytes = (stop-start)*row_size*size
                parent.file.seek(parent.data_start+info['data_offsets'][0]+start*row_size*size)
                data = bytearray(nbytes)
                view = memoryview(data)
                pos = 0
                while pos < nbytes:
                    read = parent.file.readinto(view[pos:])
                    assert read, (key, pos, nbytes)
                    pos += read
                return parent.torch.frombuffer(data, dtype=dtype).reshape(stop-start, *shape[1:])

        return Slice()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    roots = [args.project / 'outputs/math_warmup_ab' / arm / job
             for arm, job in [('math-w0-seed42', '196419'), ('math-w10-seed42', '196420')]]
    provenance = [json.loads((r / 'provenance.json').read_text()) for r in roots]
    assert provenance[0]['base_model'] == provenance[1]['base_model']
    models = {'base': Path(provenance[0]['base_model'])}
    for label, root in zip(['w0', 'w10'], roots):
        for stage, directory in [('math', '01-math'), ('science', '02-science')]:
            models[f'{label}_{stage}'] = root / 'hf_models' / directory
    edges = [(f'{arm}_math', 'base') for arm in ['w0', 'w10']]
    edges += [(f'{arm}_science', f'{arm}_math') for arm in ['w0', 'w10']]
    edges += [(f'{arm}_science', 'base') for arm in ['w0', 'w10']]
    edges += [('w10_math', 'w0_math'), ('w10_science', 'w0_science')]
    stats = {f'{a} - {b}': {} for a, b in edges}
    maps = {}
    for label, path in models.items():
        index = path / 'model.safetensors.index.json'
        if index.exists():
            maps[label] = json.loads(index.read_text())['weight_map']
        else:
            maps[label] = {}
            for file in path.glob('*.safetensors'):
                with BufferedTensorFile(file, torch) as f:
                    maps[label].update({k: file.name for k in f.keys()})
    keys = sorted(maps['base'])
    assert keys
    aliases = {}
    for label, mapping in maps.items():
        extra, missing = set(mapping)-set(keys), set(keys)-set(mapping)
        if extra == {'lm_head.weight'} and not missing:
            config = json.loads((models[label] / 'config.json').read_text())
            assert config.get('tie_word_embeddings') is True, label
            aliases[label] = ('lm_head.weight', 'model.embed_tokens.weight')
        else:
            assert not extra and not missing, (label, extra, missing)
    started = time.time()
    with ExitStack() as stack:
        handles = {label: {file: stack.enter_context(BufferedTensorFile(path / file, torch))
                           for file in set(maps[label].values())} for label, path in models.items()}
        for label, (alias, target) in aliases.items():
            a = handles[label][maps[label][alias]].get_slice(alias)
            b = handles[label][maps[label][target]].get_slice(target)
            assert a.get_shape() == b.get_shape(), label
            for start in range(0, a.get_shape()[0], 8192):
                assert torch.equal(a[start:start+8192], b[start:start+8192]), ('Tied weights differ', label)
            print(json.dumps(dict(tied_alias_verified=label)), flush=True)
        for number, key in enumerate(keys):
            slices = {label: handles[label][maps[label][key]].get_slice(key) for label in models}
            shapes = [s.get_shape() for s in slices.values()]
            assert all(s == shapes[0] for s in shapes), key
            shape = shapes[0]
            match = re.search(r'model\.layers\.(\d+)\.', key)
            group = f'layer_{int(match[1]):02d}' if match else key.rsplit('.', 1)[0]
            row_size = math.prod(shape[1:])
            stride = max(1, 8388608 // max(1, row_size))
            for start in range(0, shape[0], stride):
                tensors = {label: s[start:start + stride].to(torch.float64).reshape(-1)
                           for label, s in slices.items()}
                for a, b in edges:
                    x, y = tensors[a], tensors[b]
                    delta = x - y
                    totals = stats[f'{a} - {b}'].setdefault(group, dict(n=0, delta_sq=0., ref_sq=0., changed=0, max_abs=0.))
                    totals['n'] += x.numel()
                    totals['delta_sq'] += float(torch.dot(delta, delta))
                    totals['ref_sq'] += float(torch.dot(y, y))
                    totals['changed'] += int(torch.count_nonzero(delta))
                    totals['max_abs'] = max(totals['max_abs'], float(delta.abs().max()))
            if number % 25 == 0:
                print(json.dumps(dict(tensor=number, total=len(keys), key=key, elapsed=time.time()-started)), flush=True)
    def summarize(rows):
        n = sum(r['n'] for r in rows)
        ds = sum(r['delta_sq'] for r in rows)
        rs = sum(r['ref_sq'] for r in rows)
        return dict(parameters=n, l2=math.sqrt(ds), relative_l2=math.sqrt(ds/rs),
                    rms=math.sqrt(ds/n), changed_fraction=sum(r['changed'] for r in rows)/n,
                    max_abs=max(r['max_abs'] for r in rows))
    result = dict(models={k:str(v) for k,v in models.items()}, device='cpu',
                  accumulation_dtype='float64', io_method='buffered safetensors reads', verified_tied_aliases=aliases,
                  note='Unique tied parameters counted once after exact alias equality checks; endpoint displacement, not path length. Changed fraction depends on checkpoint precision.',
                  elapsed_seconds=time.time()-started, comparisons={})
    for edge, groups in stats.items():
        result['comparisons'][edge] = dict(total=summarize(list(groups.values())),
                                          groups={k:summarize([v]) for k,v in groups.items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v['total'] for k,v in result['comparisons'].items()}, indent=2), flush=True)


if __name__ == '__main__':
    main()
