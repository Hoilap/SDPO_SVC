# Copyright 2026 OpenAI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

_JSON_COLUMNS = b"rollout.json_columns"
_SCALAR_TYPES = {str, bool, int, float}


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot encode rollout value of type {type(value).__name__}")


def write_rollout_parquet(dump_path, step, inputs, outputs, gts, scores, reward_extra_infos):
    """Save a step's samples to a Zstd-compressed Parquet file."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    count = len(inputs)
    columns = {"input": inputs, "output": outputs, "gts": gts, "score": scores, "step": [step] * count}
    columns.update({name: values for name, values in reward_extra_infos.items() if len(values) == count})

    arrays = {}
    json_columns = []
    for name, values in columns.items():
        values = [value.item() if isinstance(value, np.generic) else value for value in values]
        types = {type(value) for value in values if value is not None}
        if len(types) <= 1 and types <= _SCALAR_TYPES:
            try:
                arrays[name] = pa.array(values)
                continue
            except (pa.ArrowInvalid, OverflowError):
                pass

        # Structured or mixed values keep their per-row JSON representation.
        # Ground truths and reward fields can have different shapes across tasks.
        json_columns.append(name)
        arrays[name] = pa.array(
            [None if value is None else json.dumps(value, ensure_ascii=False, default=_json_default) for value in values],
            type=pa.string(),
        )

    table = pa.table(arrays, metadata={_JSON_COLUMNS: json.dumps(json_columns).encode()})
    directory = Path(dump_path)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{step}.parquet"
    with TemporaryDirectory(prefix=".rollout-", dir=directory) as temporary_directory:
        path = Path(temporary_directory) / destination.name
        pq.write_table(table, path, compression="zstd")
        path.replace(destination)
    return destination


def iter_rollout_parquet(path):
    """Yield sample records, decoding columns with mixed or structured values."""
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as parquet:
        metadata = parquet.schema_arrow.metadata or {}
        json_columns = json.loads(metadata.get(_JSON_COLUMNS, b"[]"))
        for batch in parquet.iter_batches():
            for row in batch.to_pylist():
                for name in json_columns:
                    if row[name] is not None:
                        row[name] = json.loads(row[name])
                yield row
