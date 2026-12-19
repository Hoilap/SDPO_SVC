"""Use the frozen evaluator with the job's CPU budget and a valid dummy train batch."""

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

from experiments.continual import warmup_ab_evaluate


def run_evaluation(command, **kwargs):
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "reference_study.json").read_text())
    dummy_train = next(path for path in manifest["validation"]["math"]
                       if Path(path).stem == "math500")
    changes = {
        "ray_kwargs.ray_init.num_cpus": "16",
        "data.train_files": json.dumps([dummy_train]),
    }
    resolved = []
    for argument in command:
        key, separator, value = argument.partition("=")
        resolved.append(key + separator + changes.pop(key, value))
    assert not changes, changes
    output = next(arg.split("=", 1)[1] for arg in resolved
                  if arg.startswith("trainer.validation_data_dir="))
    (Path(output) / "invocation.json").write_text(json.dumps(resolved, indent=2) + "\n")
    return subprocess.run(resolved, **kwargs)


if __name__ == "__main__":
    warmup_ab_evaluate.subprocess = SimpleNamespace(run=run_evaluation)
    warmup_ab_evaluate.main()
