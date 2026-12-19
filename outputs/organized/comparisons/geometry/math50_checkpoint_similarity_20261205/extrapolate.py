"""Build a fixed-direction Math50 extrapolation from original FP32 actor weights."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
import tempfile

import torch
from torch.distributed.tensor import DTensor
from safetensors import safe_open
from safetensors.torch import save_file

from measure import BASE, OUT, ROOT

STUDY = OUT / "sdpo_full/study-20261117-lr1e6-m50-s50-t50-c20"
ORIGINAL = STUDY / "sdpo/hf_models/01-math-raw"
ACTOR = STUDY / "sdpo/checkpoints/math/global_step_50/actor"


def merge(name, shards):
    tensors = [shard[name] for shard in shards]
    first = tensors[0]
    if isinstance(first, DTensor):
        if len(first.placements) != 1 or any(t.placements != first.placements for t in tensors):
            raise ValueError(f"Inconsistent actor placement for {name}")
        placement, = first.placements
        parts = [tensor.to_local() for tensor in tensors]
        if placement.is_shard():
            result = torch.cat(parts, dim=placement.dim)
        elif placement.is_replicate() and all(torch.equal(parts[0], part) for part in parts[1:]):
            result = parts[0]
        else:
            raise ValueError(f"Unexpected actor placement for {name}")
    elif all(torch.equal(first, tensor) for tensor in tensors[1:]):
        result = first
    else:
        raise ValueError(f"Unexpected non-distributed tensor for {name}")
    if result.dtype != torch.float32 or tuple(result.shape) != tuple(first.shape):
        raise ValueError(f"Expected an original FP32 actor tensor for {name}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=10.0)
    args = parser.parse_args()
    scale = args.scale
    if not math.isfinite(scale) or scale <= 0:
        parser.error("--scale must be finite and positive")
    scale_text = str(scale).removesuffix(".0")
    tag = scale_text.replace(".", "p")
    output = ROOT / f"669355-50-delta{tag}x"
    torch.set_num_threads(2)
    if output.exists():
        raise FileExistsError(output)
    paths = sorted(ACTOR.glob("model_world_size_4_rank_*.pt"))
    if len(paths) != 4:
        raise ValueError(f"Expected four actor shards in {ACTOR}")
    shards = [torch.load(path, mmap=True, map_location="cpu", weights_only=False) for path in paths]
    if any(shard.keys() != shards[0].keys() for shard in shards):
        raise ValueError("Inconsistent actor shard keys")
    index = json.loads((BASE / "model.safetensors.index.json").read_text())
    original = json.loads((ORIGINAL / "model.safetensors.index.json").read_text())
    files = defaultdict(list)
    for name, filename in index["weight_map"].items():
        files[filename].append(name)
    base_keys = index["weight_map"].keys()
    original_keys = original["weight_map"].keys()
    if not base_keys <= original_keys or not base_keys <= shards[0].keys():
        raise ValueError("Base, original export, and actor have inconsistent weight keys")
    embed, head = "model.embed_tokens.weight", "lm_head.weight"
    omitted = original_keys - base_keys
    if omitted:
        if omitted != {head} or not all(json.loads((path / "config.json").read_text())["tie_word_embeddings"]
                                        for path in (BASE, ORIGINAL)):
            raise ValueError(f"Unexpected additional weights in the historical export: {omitted}")
        with (safe_open(ORIGINAL / original["weight_map"][embed], framework="pt", device="cpu") as e,
              safe_open(ORIGINAL / original["weight_map"][head], framework="pt", device="cpu") as h):
            if not torch.equal(e.get_tensor(embed), h.get_tensor(head)):
                raise ValueError("Historical output head is not tied to the token embeddings")
    print(f"Loaded actor metadata for {len(index['weight_map'])} weights.", flush=True)

    staging = Path(tempfile.mkdtemp(dir=ROOT, prefix=f".delta{tag}x-"))
    try:
        for path in ORIGINAL.iterdir():
            if path.is_file() and path.suffix != ".safetensors" and path.name != "model.safetensors.index.json":
                shutil.copy2(path, staging / path.name)
        total_size = 0
        for filename, names in files.items():
            scaled = {}
            with safe_open(BASE / filename, framework="pt", device="cpu") as base:
                for name in names:
                    with safe_open(ORIGINAL / original["weight_map"][name], framework="pt", device="cpu") as prior:
                        evaluated = prior.get_tensor(name)
                    trained = merge(name, shards)
                    if not torch.equal(trained.to(evaluated.dtype), evaluated):
                        raise ValueError(f"Actor does not reproduce the historical evaluation tensor {name}")
                    if name == embed and head in omitted and head in shards[0]:
                        if not torch.equal(trained, merge(head, shards)):
                            raise ValueError("FP32 actor output head is not tied to the token embeddings")
                    initial = base.get_tensor(name).float()
                    if initial.shape != trained.shape:
                        raise ValueError(f"Shape mismatch for {name}")
                    tensor = initial.add_((trained - initial) * scale)
                    total_size += tensor.numel() * tensor.element_size()
                    scaled[name] = tensor
            save_file(scaled, staging / filename, metadata={"format": "pt"})
            print(f"Saved {filename}", flush=True)
            del scaled
        index["metadata"]["total_size"] = total_size
        (staging / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
        (staging / "extrapolation.json").write_text(json.dumps(dict(
            base=str(BASE), actor_shards=[str(path) for path in paths], original_eval_checkpoint=str(ORIGINAL),
            step=50, original_lr=1e-6, scale=scale, dtype="FP32",
            formula=f"base + {scale_text} * (actor - base)", weight_count=len(index["weight_map"]),
            tied_weights_omitted=sorted(omitted),
        ), indent=2) + "\n")
        staging.rename(output)
    except Exception:
        shutil.rmtree(staging)
        raise
    print(f"EXTRAPOLATION COMPLETE {output}", flush=True)


if __name__ == "__main__":
    main()
