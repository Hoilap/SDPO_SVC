import copy
import importlib.util
import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Load the isolated optimizer without importing the complete Ray/verl stack.
spec = importlib.util.spec_from_file_location("tail_adamw", Path(__file__).parents[2] / "verl/utils/tail_adamw.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
TailAdamW, amplify_tail = module.TailAdamW, module.amplify_tail


def test_tail_projection_and_norm():
    torch.manual_seed(5)
    d = torch.randn(8, 6)
    u = torch.linalg.qr(torch.randn(8, 2)).Q
    v = torch.linalg.qr(torch.randn(6, 2)).Q
    for gamma in [1.1, 1.25]:
        tail = (torch.eye(8) - u @ u.T) @ d @ (torch.eye(6) - v @ v.T)
        raw = d + (gamma - 1) * tail
        expected = raw * (d.norm() / raw.norm())
        actual = amplify_tail(d, u, v, gamma)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.norm(), d.norm())
    assert torch.equal(amplify_tail(d, u, v, 1), d)
    assert torch.count_nonzero(amplify_tail(torch.zeros_like(d), u, v, 1.25)) == 0
    with pytest.raises(FloatingPointError):
        amplify_tail(d * float("nan"), u, v, 1.1)


@pytest.mark.parametrize("gamma", [1.0, 1.1, 1.25])
def test_adam_moments_decay_fixed_reference_and_refresh(gamma):
    torch.manual_seed(7)
    initial = torch.randn(7, 5)
    p = torch.nn.Parameter(initial.clone())
    q = torch.nn.Parameter(initial.clone())
    opt = TailAdamW([p], lr=0.003, weight_decay=0.1, tail_gamma=gamma,
                   tail_rank=2, tail_interval=10)
    reference = torch.optim.AdamW([q], lr=0.003, weight_decay=0.1)
    cached = None
    for i in range(31):
        before = p.detach().clone()
        gradient = torch.randn_like(p)
        p.grad = gradient.clone()
        q.grad = gradient.clone()
        # Reference AdamW starts from the SAME current weight for decay comparison.
        q.data.copy_(before)
        reference.step()
        opt.step()
        for key in ["step", "exp_avg", "exp_avg_sq"]:
            torch.testing.assert_close(opt.state[p][key], reference.state[q][key], rtol=0, atol=0)
        if (i + 1) % 10 != 0 or gamma == 1:
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        else:
            if (i + 1) % 10 == 0:
                u, _, vh = torch.linalg.svd(before - initial, full_matrices=False)
                cached = u[:, :2], vh[:2].T
            u, v = opt.tail_bases[p, 0]
            # Compare projectors; SVD vector signs are arbitrary.
            torch.testing.assert_close(u @ u.T, cached[0] @ cached[0].T)
            torch.testing.assert_close(v @ v.T, cached[1] @ cached[1].T)
            state = reference.state[q]
            step = i + 1
            d = -0.003 * state["exp_avg"] / (1 - 0.9**step)
            d /= state["exp_avg_sq"].sqrt() / math.sqrt(1 - 0.999**step) + 1e-8
            expected = before * (1 - 0.003 * 0.1) + amplify_tail(d, *cached, gamma)
            torch.testing.assert_close(p, expected)
        torch.testing.assert_close(opt.tail_initial[p], initial, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="resume"):
        opt.load_state_dict(opt.state_dict())


def test_zero_delta_zero_update_and_flat_nonmatrix_padding():
    # Emulate one FSDP flat parameter containing a matrix, norm and padding.
    p = torch.nn.Parameter(torch.arange(10, dtype=torch.float32))
    p._shapes = [torch.Size([2, 3]), torch.Size([2])]
    p._numels = [6, 2]
    p._fqns = ["linear.weight", "norm.weight"]
    q = torch.nn.Parameter(p.detach().clone())
    opt = TailAdamW([p], lr=0.01, tail_rank=1, tail_interval=1)
    base = torch.optim.AdamW([q], lr=0.01)
    for _ in range(2):
        p.grad = torch.zeros_like(p)
        q.grad = p.grad.clone()
        base.step()
        opt.step()
    torch.testing.assert_close(p, q, rtol=0, atol=0)
    # Padding and norms keep ordinary updates even after nonzero intervention.
    p.grad = torch.arange(10, dtype=torch.float32)
    q.data.copy_(p.detach())
    q.grad = p.grad.clone()
    base.step()
    opt.step()
    torch.testing.assert_close(p[6:], q[6:], rtol=0, atol=0)


def test_zero_cumulative_delta_has_no_arbitrary_principal_basis():
    p = torch.nn.Parameter(torch.zeros(4, 3))
    opt = TailAdamW([p], lr=0.0, tail_rank=2, tail_interval=1)
    for _ in range(2):
        p.grad = torch.zeros_like(p)
        opt.step()
    u, v = opt.tail_bases[p, 0]
    assert u.shape == (4, 0) and v.shape == (3, 0)
    assert torch.count_nonzero(p) == 0


def test_adaptive_basis_uses_minimum_rank_reaching_half_energy(capsys):
    initial = torch.zeros(4, 3)
    p = torch.nn.Parameter(initial.clone())
    q = torch.nn.Parameter(initial.clone())
    opt = TailAdamW([p], lr=0.01, tail_interval=2, tail_energy_fraction=0.5)
    reference = torch.optim.AdamW([q], lr=0.01)
    p.grad = torch.zeros_like(p)
    q.grad = torch.zeros_like(q)
    opt.step()
    reference.step()
    before = torch.zeros_like(p)
    before[:3] = torch.diag(torch.tensor([4.0, 3.0, 3.0]))
    with torch.no_grad():
        p.copy_(before)
        q.copy_(before)
    p.grad = torch.arange(12, dtype=p.dtype).reshape_as(p)
    q.grad = p.grad.clone()
    reference.step()
    opt.step()

    u, v = opt.tail_bases[p, 0]
    assert u.shape == (4, 2) and v.shape == (3, 2)
    d = q.detach() - before * (1 - 0.01 * 0.01)
    torch.testing.assert_close(p, before * (1 - 0.01 * 0.01) + amplify_tail(d, u, v, 1.1))
    records = [json.loads(line.removeprefix("TAIL_METRIC ")) for line in capsys.readouterr().out.splitlines()]
    result = next(record for record in records if record["kind"] == "svd")
    assert result["cumulative_tail_energy_fraction"] == pytest.approx(9 / 34)


def _distributed_worker(rank, init_file):
    dist.init_process_group("gloo", init_method="file://" + init_file, rank=rank, world_size=2)
    try:
        torch.manual_seed(19)
        initial = torch.randn(30)
        p = torch.nn.Parameter(initial[rank * 15:(rank + 1) * 15].clone())
        p._shapes = [torch.Size([4, 5]), torch.Size([3, 2]), torch.Size([2])]
        p._numels = [20, 6, 2]
        p._fqns = ["first.weight", "second.weight", "norm.weight"]
        matrix = torch.nn.Parameter(initial[:20].view(4, 5).clone())
        second = torch.nn.Parameter(initial[20:26].view(3, 2).clone())
        vector = torch.nn.Parameter(initial[26:28].clone())
        padding = torch.nn.Parameter(initial[28:].clone())
        options = dict(lr=0.01, tail_rank=2, tail_gamma=1.25, tail_interval=2)
        sharded = TailAdamW([p], **options)
        reference = TailAdamW([matrix, second, vector, padding], **options)
        for step in range(1, 7):
            grad = torch.randn(30)
            p.grad = grad[rank * 15:(rank + 1) * 15].clone()
            matrix.grad = grad[:20].view(4, 5).clone()
            second.grad = grad[20:26].view(3, 2).clone()
            vector.grad = grad[26:28].clone()
            padding.grad = grad[28:].clone()
            reference.step()
            with patch.object(torch.linalg, "svd", wraps=torch.linalg.svd) as svd:
                sharded.step()
                assert svd.call_count == int(step % 2 == 0)
                if svd.called:
                    assert svd.call_args.args[0].shape == (matrix.shape if rank == 0 else second.shape)
            gathered = torch.empty(30)
            dist.all_gather_into_tensor(gathered, p.detach())
            expected = torch.cat([matrix.flatten(), second.flatten(), vector, padding])
            torch.testing.assert_close(gathered, expected, rtol=1e-5, atol=1e-6)

        # Real FSDP1 metadata and forward/backward lifecycle, including a matrix
        # crossing shard boundaries and vector parameters in the same flat.
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        torch.manual_seed(23)
        model = torch.nn.Sequential(torch.nn.Linear(5, 4), torch.nn.LayerNorm(4))
        unsharded = copy.deepcopy(model)
        wrapped = FSDP(model, device_id=torch.device("cpu"), use_orig_params=False)
        options = dict(lr=0.01, tail_energy_fraction=0.5, tail_gamma=1.1, tail_interval=2)
        actual_opt = TailAdamW(wrapped.parameters(), **options)
        expected_opt = TailAdamW(unsharded.parameters(), **options)
        for _ in range(5):
            batch = torch.randn(3, 5)
            target = torch.randn(3, 4)
            actual_opt.zero_grad()
            expected_opt.zero_grad()
            (wrapped(batch) - target).square().sum().backward()
            (unsharded(batch) - target).square().sum().backward()
            actual_opt.step()
            expected_opt.step()
            with FSDP.summon_full_params(wrapped):
                for actual, expected in zip(wrapped.parameters(), unsharded.parameters(), strict=True):
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)
    finally:
        dist.destroy_process_group()


def test_two_rank_flat_shards_match_complete_matrix_updates(tmp_path):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        mp.start_processes(_distributed_worker, args=(str(tmp_path / "gloo"),), nprocs=2,
                           join=True, start_method="fork")
    finally:
        torch.set_num_threads(previous_threads)
