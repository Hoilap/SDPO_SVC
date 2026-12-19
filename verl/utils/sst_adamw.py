"""Project the applied AdamW update using SST (arXiv:2610.22293v1, Algorithm 1)."""

import json
import math
import time
from dataclasses import dataclass

import torch
import torch.distributed as dist

_TARGETS = {
    ("self_attn", f"{name}_proj", "weight") for name in ("q", "k", "v", "o")
} | {
    ("mlp", f"{name}_proj", "weight") for name in ("gate", "up", "down")
}


@dataclass(frozen=True)
class _Matrix:
    start: int
    end: int
    shape: tuple
    protected: int
    owner: int


@dataclass(frozen=True)
class _Basis:
    left: torch.Tensor
    right: torch.Tensor
    left_is_free: bool
    right_is_free: bool

    @classmethod
    def from_weight(cls, weight, protected):
        if weight.is_cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(torch.cuda.current_stream(weight.device))
        else:
            start_time = time.perf_counter()
        left, _, vh = torch.linalg.svd(weight, full_matrices=False)
        if weight.is_cuda:
            end.record(torch.cuda.current_stream(weight.device))
        else:
            svd_seconds = time.perf_counter() - start_time
        rows, cols = weight.shape
        # On the shorter side, the thin SVD contains the entire complement.
        # Use it when it is smaller, and retain the rectangular null space on
        # the other side by taking the complement of its protected vectors.
        left_is_free = rows <= cols and rows - protected < protected
        right_is_free = cols <= rows and cols - protected < protected
        left = left[:, protected:] if left_is_free else left[:, :protected]
        right = vh[protected:] if right_is_free else vh[:protected]
        basis = cls(
            left.contiguous().to("cpu", copy=True),
            right.T.contiguous().to("cpu", copy=True),
            left_is_free,
            right_is_free,
        )
        if weight.is_cuda:
            # The blocking CPU transfers above complete the SVD stream.
            svd_seconds = start.elapsed_time(end) / 1000
        return basis, svd_seconds

    def project(self, update):
        left, right = self.left.to(update.device), self.right.to(update.device)
        # Reduce to free coordinates early to avoid full-sized intermediates
        # in the high-protection regime.
        if self.left_is_free:
            update = left.T @ update
        if self.right_is_free:
            update = update @ right
        if not self.left_is_free:
            update = update - left @ (left.T @ update)
        if not self.right_is_free:
            update = update - (update @ right) @ right.T
        if self.left_is_free:
            update = left @ update
        if self.right_is_free:
            update = update @ right.T
        return update


class SSTAdamW(torch.optim.AdamW):
    """AdamW with SST on Qwen attention and MLP weights.

    Supports FP32 FSDP1 FULL_SHARD over the default world group with
    use_orig_params=False. Standalone, unsharded 2D parameters are treated
    as explicit projection targets. Bases are distributed by matrix and
    cached on CPU to free GPU memory between projections.
    """

    def __init__(self, params, *, sst_protection=0.99, sst_refresh_interval=10, **kwargs):
        if not 0 < sst_protection < 1:
            raise ValueError("sst_protection must be strictly between zero and one")
        if not isinstance(sst_refresh_interval, int) or sst_refresh_interval < 0:
            raise ValueError("sst_refresh_interval must be a nonnegative integer (0 means fixed basis)")
        super().__init__(params, **kwargs)
        self.sst_refresh_interval = sst_refresh_interval
        self.completed_steps = 0
        self._total_refresh_seconds = 0.0
        self._total_svd_gpu_seconds = 0.0
        self._targets = {}
        self._bases = {}
        self._rank = dist.get_rank() if dist.is_initialized() else 0
        self._world_size = dist.get_world_size() if dist.is_initialized() else 1
        matrix_index = 0
        for group in self.param_groups:
            if group["differentiable"] or group["capturable"] or group["fused"]:
                raise ValueError("SST requires non-differentiable, non-capturable, non-fused AdamW")
            for param in group["params"]:
                if param.dtype != torch.float32 or hasattr(param, "placements"):
                    raise ValueError("SSTAdamW requires FP32 local optimizer parameters")
                matrices = []
                for start, end, shape in self._matrix_ranges(param):
                    protected = math.floor(sst_protection * min(shape))
                    if protected:
                        owner = matrix_index % self._world_size if hasattr(param, "_fqns") else self._rank
                        matrices.append(_Matrix(start, end, shape, protected, owner))
                        matrix_index += 1
                if matrices:
                    self._targets[param] = matrices
        if not self._targets:
            raise ValueError("SST found no attention/MLP matrices with a positive protected rank")

    def load_state_dict(self, state_dict):
        raise RuntimeError("SSTAdamW checkpoint resume requires the active bases and refresh counter")

    def _matrix_ranges(self, param):
        if not hasattr(param, "_fqns"):
            if param.ndim == 2:
                yield 0, param.numel(), tuple(param.shape)
            return
        if param._params is not None:
            raise ValueError("SSTAdamW requires FSDP1 use_orig_params=False")
        # FlatParameter can contain padding between tensors as well as shard
        # padding at the end. Only original tensors have names and shapes.
        entries = iter(zip(param._fqns, param._shapes, strict=True))
        offset = 0
        for size, is_padding in zip(param._numels_with_padding, param._is_padding_mask, strict=True):
            if not is_padding:
                name, shape = next(entries)
                if len(shape) == 2 and tuple(name.split(".")[-3:]) in _TARGETS:
                    yield offset, offset + size, tuple(shape)
            offset += size
        if param.numel() != math.ceil(offset / self._world_size):
            raise ValueError("SSTAdamW requires FSDP1 sharding over the default world group")

    def _gather(self, param, shard):
        local = shard.flatten()
        if self._world_size == 1 or not hasattr(param, "_fqns"):
            return local
        full = local.new_empty(local.numel() * self._world_size)
        dist.all_gather_into_tensor(full, local.contiguous())
        return full

    def _refresh(self):
        start_time = time.perf_counter()
        svd_seconds = 0.0
        matrix_count = 0
        for param, matrices in self._targets.items():
            full = self._gather(param, param)
            for matrix in matrices:
                if matrix.owner == self._rank:
                    weight = full[matrix.start:matrix.end].view(matrix.shape)
                    basis, elapsed = _Basis.from_weight(weight, matrix.protected)
                    self._bases[param, matrix.start] = basis
                    svd_seconds += elapsed
                    matrix_count += 1
        local = param.new_tensor([time.perf_counter() - start_time, svd_seconds, matrix_count])
        if self._world_size > 1:
            all_ranks = local.new_empty(self._world_size * local.numel())
            dist.all_gather_into_tensor(all_ranks, local)
        else:
            all_ranks = local
        if self._rank == 0:
            wall_times, svd_times, matrix_counts = all_ranks.cpu().view(-1, 3).T.tolist()
            self._total_refresh_seconds += max(wall_times)
            self._total_svd_gpu_seconds += sum(svd_times)
            print("SST_BASIS_TIMING " + json.dumps({
                "completed_optimizer_steps": self.completed_steps,
                "next_optimizer_step": self.completed_steps + 1,
                "device": param.device.type,
                "matrix_count": int(sum(matrix_counts)),
                "refresh_wall_seconds_max_rank": max(wall_times),
                "svd_seconds_max_rank": max(svd_times),
                "svd_seconds_sum_ranks": sum(svd_times),
                "svd_seconds_by_rank": svd_times,
                "stage_refresh_wall_seconds": self._total_refresh_seconds,
                "stage_svd_seconds_sum_ranks": self._total_svd_gpu_seconds,
            }), flush=True)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("SSTAdamW does not support optimizer closures")
        # Initialize from stage-start weights. Subsequent refreshes materialize
        # before steps 11, 21, ... from weights produced by steps 10, 20, ...
        interval = self.sst_refresh_interval
        if self.completed_steps == 0 or (interval and self.completed_steps % interval == 0):
            self._refresh()

        before = {param: param.detach().clone() for param in self._targets if param.grad is not None}
        loss = super().step()
        for param, previous in before.items():
            # Include decoupled weight decay in the proposal, as in Algorithm 1.
            # AdamW owns the full-gradient moments and updates the other weights.
            update = self._gather(param, param - previous)
            projected = torch.zeros_like(update)
            for matrix in self._targets[param]:
                if matrix.owner == self._rank:
                    piece = update[matrix.start:matrix.end].view(matrix.shape)
                    projected[matrix.start:matrix.end].copy_(
                        self._bases[param, matrix.start].project(piece).flatten()
                    )

            sharded = self._world_size > 1 and hasattr(param, "_fqns")
            if sharded:
                dist.all_reduce(projected)
            offset = self._rank * param.numel() if sharded else 0
            for matrix in self._targets[param]:
                start = max(matrix.start, offset)
                end = min(matrix.end, offset + param.numel())
                if start < end:
                    local_slice = slice(start - offset, end - offset)
                    param.view(-1)[local_slice].copy_(previous.view(-1)[local_slice] + projected[start:end])

        self.completed_steps += 1
        return loss
