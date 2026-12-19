"""Read contiguous FSDP rank-4 checkpoint storages without importing PyTorch."""

from collections import OrderedDict
from io import BytesIO
import math
import pickle
from zipfile import ZIP_STORED, ZipFile


class Metadata:
    def __new__(cls, *args):
        instance = object.__new__(cls)
        instance.args = args
        return instance

    def __init__(self, *args):
        pass

    def __setstate__(self, state):
        self.state = state


class Shard(Metadata):
    pass


def dense(storage, offset, shape, stride, *_):
    return storage, offset, shape, stride


def distributed(rebuild, tensor_type, args, state):
    assert rebuild is Metadata and tensor_type is Metadata
    assert state[0] is None and len(state) == 2
    fields = state[1]
    spec = fields["_spec"].state
    placement, = spec["placements"]
    assert isinstance(placement, Shard) and placement.state["dim"] == 0
    return args[1], args[2], fields["_local_tensor"]


class CheckpointMetadata(pickle.Unpickler):
    globals = {
        ("collections", "OrderedDict"): OrderedDict,
        ("torch", "FloatStorage"): "F32",
        ("torch", "IntStorage"): "I32",
        ("torch", "Size"): tuple,
        ("torch", "float32"): "F32",
        ("torch", "device"): Metadata,
        ("torch.serialization", "_get_layout"): Metadata,
        ("torch._tensor", "_rebuild_from_type_v2"): distributed,
        ("torch._utils", "_rebuild_tensor_v2"): dense,
        ("torch._utils", "_rebuild_wrapper_subclass"): Metadata,
        ("torch.distributed.device_mesh", "DeviceMesh"): Metadata,
        ("torch.distributed.tensor", "DTensor"): Metadata,
        ("torch.distributed.tensor._dtensor_spec", "DTensorSpec"): Metadata,
        ("torch.distributed.tensor._dtensor_spec", "TensorMeta"): Metadata,
        ("torch.distributed.tensor.placement_types", "Shard"): Shard,
    }

    def find_class(self, module, name):
        return self.globals[module, name]

    def persistent_load(self, storage):
        return storage


class ArchivedActorSource:
    def __init__(self, path, suffixes):
        self.paths = [path / f"model_world_size_4_rank_{rank}.pt" for rank in range(4)]
        self.parts = []
        for shard in self.paths:
            with ZipFile(shard) as archive:
                prefix, = {name.split("/", 1)[0] for name in archive.namelist()}
                assert archive.read(f"{prefix}/byteorder") == b"little"
                entries = CheckpointMetadata(BytesIO(archive.read(f"{prefix}/data.pkl"))).load()
                records = {}
                for key, tensor in entries.items():
                    if not key.endswith(suffixes):
                        continue
                    dtype, shape, local = tensor
                    storage, offset, local_shape, stride = local
                    kind, storage_dtype, record, device, elements = storage
                    assert dtype == storage_dtype == "F32" and kind == "storage" and device == "cpu", key
                    assert offset == 0 and len(shape) == len(local_shape) == 2, key
                    assert shape[1] == local_shape[1] and stride == (shape[1], 1), key
                    assert elements == math.prod(local_shape), key
                    location = f"{prefix}/data/{record}"
                    info = archive.getinfo(location)
                    assert info.compress_type == ZIP_STORED and info.file_size == 4 * elements, key
                    records[key] = (location, shape, local_shape)
                self.parts.append(records)
        self.keys = self.parts[0].keys()
        assert all(records.keys() == self.keys for records in self.parts)
        self.archives = None

    def get(self, name):
        import numpy as np

        if self.archives is None:
            self.archives = [ZipFile(path) for path in self.paths]
        slices = []
        shape = self.parts[0][name][1]
        for part, archive in zip(self.parts, self.archives, strict=True):
            location, stored_shape, local_shape = part[name]
            assert stored_shape == shape, name
            slices.append(np.frombuffer(archive.read(location), dtype="<f4").reshape(local_shape))
        weights = np.concatenate(slices, axis=0, dtype=np.float64)
        assert weights.shape == shape, name
        return weights, "torch.float32"
