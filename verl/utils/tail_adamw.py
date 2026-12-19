"""AdamW tail intervention for FSDP1 flat parameters.

The ordinary AdamW step owns momentum and decoupled decay. We reconstruct its
adaptive increment from the updated moments, then add only D_star - D. No
subtraction of rounded model weights is used to estimate the increment.
"""

import json
import math
import time

import torch
import torch.distributed as dist


def amplify_tail(update, u, v, gamma):
    """Return the norm-matched update; reject nonfinite arithmetic."""
    if not torch.isfinite(update).all():
        raise FloatingPointError("Nonfinite original AdamW increment")
    norm = torch.linalg.vector_norm(update)
    if norm == 0 or gamma == 1:
        return update
    left = u.T @ update
    right = update @ v
    tail = update - u @ left - right @ v.T + u @ (left @ v) @ v.T
    scaled = update + (gamma - 1) * tail
    scaled_norm = torch.linalg.vector_norm(scaled)
    if not torch.isfinite(scaled_norm) or scaled_norm <= 0:
        raise FloatingPointError("Invalid amplified increment norm")
    result = scaled * (norm / scaled_norm)
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite norm-matched increment")
    return result


class TailAdamW(torch.optim.AdamW):
    """Single-node FULL_SHARD FSDP1, use_orig_params=False, FP32 parameters.

    All 2D matrices participate, including embeddings and the language head.
    W0 and cached bases live on CPU. Full flat tensors are gathered one at a
    time; one rank per matrix runs FP32 SVD and broadcasts the retained bases.
    Projection runs in FP32 on the parameter device. Checkpoint resume
    is deliberately unsupported: W0 must be the stage's initial weights.
    """

    def __init__(self, params, *, tail_rank=32, tail_gamma=1.1, tail_interval=10, tail_energy_fraction=None,
                 **kwargs):
        if tail_rank < 1 or tail_interval < 1 or not math.isfinite(tail_gamma) or tail_gamma < 1:
            raise ValueError("Require positive rank/interval and finite gamma >= 1")
        if tail_energy_fraction is not None and not 0 < tail_energy_fraction < 1:
            raise ValueError("Require tail_energy_fraction strictly between 0 and 1")
        super().__init__(params, **kwargs)
        self.tail_rank = int(tail_rank)
        self.tail_energy_fraction = tail_energy_fraction
        self.tail_gamma = float(tail_gamma)
        self.tail_interval = int(tail_interval)
        self.tail_step = 0
        self.tail_initial = {}
        self.tail_bases = {}
        self.tail_svd_seconds = 0.0
        for group in self.param_groups:
            if any(group.get(k, False) for k in ("amsgrad", "maximize", "capturable", "differentiable")):
                raise ValueError("TailAdamW requires ordinary non-AMSGrad AdamW")
            for p in group["params"]:
                if p.dtype != torch.float32:
                    raise ValueError("TailAdamW requires FP32 optimizer parameters")
                if p.ndim > 2 and not hasattr(p, "_shapes"):
                    raise ValueError("Expected FSDP1 flat parameters or unsharded matrices/vectors")
                if hasattr(p, "_shapes") and getattr(p, "_use_orig_params", False):
                    raise ValueError("TailAdamW requires FSDP1 use_orig_params=False")

    def load_state_dict(self, state_dict):
        raise RuntimeError("TailAdamW resume requires W0 and basis state; start the stage from its initial model")

    @staticmethod
    def _sync(device):
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    @staticmethod
    def _gather(p, local):
        if not hasattr(p, "_shapes") or not dist.is_initialized() or dist.get_world_size() == 1:
            return local.flatten().clone()
        output = torch.empty(local.numel() * dist.get_world_size(), device=local.device, dtype=local.dtype)
        dist.all_gather_into_tensor(output, local.contiguous().flatten())
        return output

    @staticmethod
    def _matrices(p):
        if not hasattr(p, "_shapes"):
            return [(0, p.numel(), tuple(p.shape), "matrix")] if p.ndim == 2 else []
        offset, result = 0, []
        for name, shape, size in zip(p._fqns, p._shapes, p._numels, strict=True):
            if len(shape) == 2:
                result.append((offset, offset + size, tuple(shape), name))
            offset += size
        return result

    def _log(self, event):
        if not dist.is_initialized() or dist.get_rank() == 0:
            print("TAIL_METRIC " + json.dumps(event), flush=True)

    def _refresh_bases(self, p, index, completed):
        sharded = hasattr(p, "_shapes") and dist.is_initialized()
        world_size = dist.get_world_size() if sharded else 1
        rank = dist.get_rank() if sharded else 0
        matrices = self._matrices(p)
        if not matrices:
            return 0.0

        full = self._gather(p, p.detach() - self.tail_initial[p].to(p.device))
        if not torch.stack([torch.isfinite(full[start:end]).all() for start, end, _, _ in matrices]).all():
            raise FloatingPointError(f"Nonfinite cumulative delta in flat parameter {index}")

        # Balance the reduced SVD work within a flat parameter. Its owners
        # compute their bases in parallel before entering any broadcasts.
        assignments = [[] for _ in range(world_size)]
        loads = [0] * world_size
        for matrix in sorted(matrices, key=lambda entry: -math.prod(entry[2]) * min(entry[2])):
            shape = matrix[2]
            owner = min(range(world_size), key=lambda i: loads[i])
            assignments[owner].append(matrix)
            loads[owner] += math.prod(shape) * min(shape)

        local_stats, local_bases = [], []
        for start, end, shape, _ in assignments[rank]:
            delta = full[start:end].view(shape)
            if torch.count_nonzero(delta) == 0:
                local_stats.append((0, 0.0, -1.0))
                continue
            self._sync(p.device)
            begin = time.perf_counter()
            u, singular, vh = torch.linalg.svd(delta, full_matrices=False)
            self._sync(p.device)
            elapsed = time.perf_counter() - begin
            r = min(self.tail_rank, singular.numel())
            energy = singular.double().square().cumsum(0)
            if self.tail_energy_fraction is not None:
                target = (1.0 - self.tail_energy_fraction) * energy[-1]
                r = int(torch.searchsorted(energy, target)) + 1
            tail_fraction = float((energy[-1] - energy[r - 1]) / energy[-1])
            local_stats.append((r, elapsed, tail_fraction))
            local_bases.extend((u[:, :r].flatten().clone(), vh[:r].T.flatten().clone()))
            del u, singular, vh

        svd_seconds = 0.0
        for owner, batch in enumerate(assignments):
            if not batch:
                continue
            stats = full.new_tensor(local_stats) if owner == rank else full.new_empty((len(batch), 3))
            if world_size > 1:
                dist.broadcast(stats, src=owner)
            records = [(int(r), elapsed, fraction) for r, elapsed, fraction in stats.tolist()]
            size = sum(r * sum(shape) for (_, _, shape, _), (r, _, _) in zip(batch, records, strict=True))
            packed = torch.cat(local_bases) if owner == rank and size else full.new_empty(size)
            if world_size > 1 and size:
                dist.broadcast(packed, src=owner)
            packed = packed.cpu()
            offset = 0
            for (start, _, shape, name), (r, elapsed, fraction) in zip(batch, records, strict=True):
                u_end = offset + shape[0] * r
                v_end = u_end + shape[1] * r
                left = packed[offset:u_end].view(shape[0], r)
                right = packed[u_end:v_end].view(shape[1], r)
                self.tail_bases[p, start] = (left, right)
                svd_seconds += elapsed
                self._log(dict(kind="svd", completed_steps=completed, next_step=completed + 1,
                               parameter=index, matrix=name, shape=shape, rank=r, seconds=elapsed, owner=owner,
                               cumulative_tail_energy_fraction=fraction if r else None))
                offset = v_end
        return svd_seconds

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("TailAdamW does not support closures")
        # Capture once, before the very first optimizer update (including LR=0).
        if not self.tail_initial:
            for group in self.param_groups:
                for p in group["params"]:
                    self.tail_initial[p] = p.detach().cpu().clone()
        completed = self.tail_step
        active = (completed + 1) % self.tail_interval == 0 and self.tail_gamma != 1
        refresh = active
        refresh_seconds = 0.0
        refresh_wall_seconds = 0.0
        if refresh:
            refresh_start = time.perf_counter()
            for group in self.param_groups:
                for index, p in enumerate(group["params"]):
                    refresh_seconds += self._refresh_bases(p, index, completed)
            refresh_wall_seconds = time.perf_counter() - refresh_start
            self.tail_svd_seconds += refresh_seconds

        loss = super().step()
        if active:
            for group in self.param_groups:
                beta1, beta2 = group["betas"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    step = float(state["step"])
                    # Exactly the ordinary AdamW adaptive increment, excluding decay.
                    denom = state["exp_avg_sq"].sqrt() / math.sqrt(1 - beta2 ** step)
                    denom.add_(group["eps"])
                    increment = state["exp_avg"] / denom
                    increment.mul_(-group["lr"] / (1 - beta1 ** step))
                    full = self._gather(p, increment)
                    for start, end, shape, _ in self._matrices(p):
                        original = full[start:end].view(shape)
                        u, v = self.tail_bases[p, start]
                        corrected = amplify_tail(original, u.to(p.device), v.to(p.device), self.tail_gamma)
                        original.copy_(corrected - original)
                    # Non-matrices (norms/biases) receive no correction.
                    if hasattr(p, "_shapes"):
                        offset = 0
                        for shape, size in zip(p._shapes, p._numels, strict=True):
                            if len(shape) != 2:
                                full[offset:offset + size].zero_()
                            offset += size
                        full[offset:].zero_()  # FSDP end padding
                    elif p.ndim != 2:
                        full.zero_()
                    rank = dist.get_rank() if hasattr(p, "_shapes") and dist.is_initialized() else 0
                    correction = full[rank * p.numel():(rank + 1) * p.numel()].view_as(p)
                    p.add_(correction)
        self.tail_step += 1
        self._log(dict(kind="step", step=self.tail_step, active=active, refresh=refresh,
                       svd_seconds=refresh_seconds, svd_total_seconds=self.tail_svd_seconds,
                       refresh_wall_seconds=refresh_wall_seconds))
        return loss
