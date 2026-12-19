"""Check three spaced layers across all seven projection types."""
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
import os

import measure_parallel as m
from measure_weights import weight_stats

LAYERS = {0, 17, 35}


def calculate(task):
    arm, name = task
    rows = m.measure(task)
    w10, w50 = (m.SOURCES[arm][label].get(name)[0] for label in ("science10", "science50"))
    return dict(arm=arm, matrix=name, comparisons=rows, raw_weights=weight_stats(w10, w50))


def main():
    import torch.distributed.tensor

    m.SOURCES = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {arm: pool.submit(m.prepare, arm, *m.ARMS[arm]) for arm in m.ARMS}
        for arm, future in futures.items():
            m.SOURCES[arm], _ = future.result()
            print(f"Loaded {arm}", flush=True)
    keys = m.SOURCES["grpo_lr1e6"]["science10"].keys
    names = sorted(n for n in keys if n.endswith(m.SUFFIXES) and int(n.split(".")[2]) in LAYERS)
    if len(names) != 21:
        raise ValueError("Expected 21 matched matrices across three layers")
    tasks = [(arm, name) for name in names for arm in m.ARMS]
    output = m.ROOT / "stratified.jsonl"
    with multiprocessing.get_context("fork").Pool(min(8, len(os.sched_getaffinity(0)))) as pool:
        with output.open("w") as stream:
            for i, record in enumerate(pool.imap_unordered(calculate, tasks), 1):
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                if i % 4 == 0:
                    print(f"Completed {i}/{len(tasks)}", flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
