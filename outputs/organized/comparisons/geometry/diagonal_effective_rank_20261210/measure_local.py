"""Run the checkpoint analysis with bounded local concurrency."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock

ROOT = Path(__file__).resolve().parent


def stage(source, cache, lock):
    with lock:
        folder = cache / hashlib.sha256(str(source).encode()).hexdigest()
        if folder.is_dir():
            return folder
        folder.mkdir()
        selected = sorted(source.glob("model*.safetensors*")) or sorted(source.glob("model_world_size_4_rank_*.pt"))
        assert selected, source
        try:
            for file in selected:
                shutil.copyfile(file, folder / file.name)
        except Exception:
            shutil.rmtree(folder)
            raise
        return folder


def run(item, cache, locks):
    index, model = item
    key = model["key"]
    if (ROOT / f"rank_{key}.csv").is_file() and (ROOT / f"per_matrix_{key}.csv").is_file():
        return key, 0
    log = ROOT / f"measure_{key}.log"
    with log.open("w") as stream:
        env = os.environ.copy()
        for field in ("base", "target"):
            path = Path(model[field])
            print(f"Staging {field} for {key}", file=stream, flush=True)
            env[f"SDPO_DIAGONAL_{field.upper()}"] = str(stage(path, cache, locks[path]))
        exit_code = subprocess.run([sys.executable, str(ROOT / "measure.py"), str(index)], cwd=ROOT,
                                   env=env, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    return key, exit_code


def main():
    inputs = json.loads((ROOT / "stage_inputs.json").read_text())
    locks = {}
    for model in inputs:
        for field in ("base", "target"):
            path = Path(model[field])
            if not path.is_dir():
                raise FileNotFoundError(path)
            locks[path] = Lock()
    workers = int(os.environ.get("SDPO_DIAGONAL_RUNS", "5"))
    common_cache = os.environ.get("SDPO_DIAGONAL_EXISTING_CACHE")
    cache_context = nullcontext(common_cache) if common_cache else TemporaryDirectory(prefix="sdpo-diagonal-", dir="/dev/shm")
    indices = [int(argument) for argument in sys.argv[1:]] if len(sys.argv) > 1 else range(len(inputs))
    selected = [(index, inputs[index]) for index in indices]
    with cache_context as temp, ThreadPoolExecutor(max_workers=workers) as pool:
        failures = []
        for key, result in pool.map(lambda item: run(item, Path(temp), locks), selected):
            print(f"{key} exit={result}", flush=True)
            if result:
                failures.append(key)
    if failures:
        raise SystemExit(f"Failed analyses: {', '.join(failures)}")


if __name__ == "__main__":
    main()
