"""Compute exact FP32 update spectra for Math 50 to Science 50."""

import argparse
import json
import math

import torch

from compute import MATH, PARTS, ROOT, SCIENCE, read
from measure_delta_spectrum import spectrum_metrics
from verl.model_merger.svc import TensorSource


def main(part):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    plan = read(ROOT / "manifest.json")
    assert plan["math"] == str(MATH) and plan["science"] == str(SCIENCE)
    names = plan["matrices"][part::PARTS]
    math_model, science_model = TensorSource(MATH), TensorSource(SCIENCE)
    path = ROOT / f"delta_part_{part:02d}.jsonl"
    existing = [json.loads(line)["matrix"] for line in path.read_text().splitlines()] if path.exists() else []
    assert existing == names[:len(existing)]
    with torch.no_grad(), path.open("a") as stream:
        for name in names[len(existing):]:
            initial, final = math_model.get_tensor(name), science_model.get_tensor(name)
            assert initial.shape == final.shape and initial.dtype == final.dtype == torch.float32
            delta = final - initial
            spectrum = spectrum_metrics(delta)
            direct = torch.linalg.vector_norm(delta.double()).item()
            assert math.isclose(spectrum["delta_norm"], direct, rel_tol=1e-5, abs_tol=1e-12), name
            rank = spectrum["rank_slots"]
            top_count = math.ceil(rank / 100)
            top_energy = math.fsum(s * s for s in spectrum["singular_values"][:top_count])
            row = dict(matrix=name, shape=spectrum["shape"], rank=rank, top_count=top_count,
                       bottom_count=spectrum["tail_slots"], delta_energy=spectrum["delta_norm"] ** 2,
                       direct_energy=direct ** 2, bottom_energy=spectrum["tail_norm"] ** 2,
                       top_energy=top_energy)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(f"{name} delta_norm={spectrum['delta_norm']:.8g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", type=int, choices=range(PARTS))
    main(parser.parse_args().part)
