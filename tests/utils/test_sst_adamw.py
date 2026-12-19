import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

spec = importlib.util.spec_from_file_location("sst_adamw", Path(__file__).parents[2] / "verl/utils/sst_adamw.py")
sst = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sst
spec.loader.exec_module(sst)


def explicit_project(anchor, update, protected):
    left, _, vh = torch.linalg.svd(anchor, full_matrices=False)
    left, right = left[:, :protected], vh[:protected].T
    return (torch.eye(anchor.shape[0]) - left @ left.T) @ update @ (torch.eye(anchor.shape[1]) - right @ right.T)


@pytest.mark.parametrize("shape", [(8, 8), (7, 11), (11, 7)])
@pytest.mark.parametrize("protected", [2, 6])
def test_projection_preserves_both_sides_and_rectangular_null_space(shape, protected):
    generator = torch.Generator().manual_seed(42)
    weight = torch.randn(shape, generator=generator)
    update = torch.randn(shape, generator=generator)
    basis, svd_seconds = sst._Basis.from_weight(weight, protected)
    assert svd_seconds >= 0
    projected = basis.project(update)
    torch.testing.assert_close(projected, explicit_project(weight, update, protected), atol=3e-6, rtol=1e-5)
    left, _, vh = torch.linalg.svd(weight, full_matrices=False)
    torch.testing.assert_close(left[:, :protected].T @ projected, torch.zeros_like(projected[:protected]),
                               atol=3e-6, rtol=0)
    torch.testing.assert_close(projected @ vh[:protected].T, torch.zeros_like(projected[:, :protected]),
                               atol=3e-6, rtol=0)


def test_refresh10_projects_every_step_including_weight_decay_and_keeps_adam_moments(capsys):
    param = torch.nn.Parameter(torch.diag(torch.tensor([2.0, 1.0])))
    reference = torch.nn.Parameter(param.detach().clone())
    bias = torch.nn.Parameter(torch.ones(2))
    reference_bias = torch.nn.Parameter(bias.detach().clone())
    opts = dict(lr=0.25, weight_decay=0.1)
    optimizer = sst.SSTAdamW([param, bias], sst_protection=0.5, **opts)
    adam = torch.optim.AdamW([reference, reference_bias], **opts)
    for step in range(1, 13):
        previous = param.detach().clone()
        if step in (1, 11):
            anchor = previous
        with torch.no_grad():
            reference.copy_(previous)
        param.grad = reference.grad = -torch.ones_like(param).tril()
        bias.grad = reference_bias.grad = -torch.ones_like(bias)
        adam.step()
        optimizer.step()
        expected = previous + explicit_project(anchor, reference.detach() - previous, 1)
        torch.testing.assert_close(param, expected)
        torch.testing.assert_close(bias, reference_bias, rtol=0, atol=0)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(optimizer.state[param][key], adam.state[reference][key], rtol=0, atol=0)
        if step <= 10:
            assert param[0, 0].item() == 2.0
        if step == 11:
            assert param[0, 0].item() > 2.0
            assert param[1, 1].item() == previous[1, 1].item()
    with pytest.raises(RuntimeError, match="resume"):
        optimizer.load_state_dict(optimizer.state_dict())
    events = [json.loads(line.removeprefix("SST_BASIS_TIMING ")) for line in capsys.readouterr().out.splitlines()]
    assert [event["completed_optimizer_steps"] for event in events] == [0, 10]
    assert all(event["matrix_count"] == 1 and event["svd_seconds_sum_ranks"] > 0 for event in events)
    assert events[-1]["stage_svd_seconds_sum_ranks"] == sum(event["svd_seconds_sum_ranks"] for event in events)


class QwenLikeBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(5, 4)
        self.self_attn = torch.nn.ModuleDict({"q_proj": torch.nn.Linear(4, 4)})
        self.mlp = torch.nn.ModuleDict({"up_proj": torch.nn.Linear(4, 7)})
        self.lm_head = torch.nn.Linear(7, 3)

    def forward(self, indices):
        hidden = self.self_attn["q_proj"](self.embed_tokens(indices))
        return self.lm_head(self.mlp["up_proj"](hidden))


def _fsdp_worker(rank, init_file):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    dist.init_process_group("gloo", init_method="file://" + init_file, rank=rank, world_size=2)
    try:
        torch.manual_seed(19)
        model = QwenLikeBlock()
        reference = copy.deepcopy(model)
        wrapped = FSDP(model, device_id=torch.device("cpu"), use_orig_params=False)
        settings = dict(lr=0.02, weight_decay=0.1)
        optimizer = sst.SSTAdamW(wrapped.parameters(), sst_protection=0.75, sst_refresh_interval=2, **settings)
        adam = torch.optim.AdamW(reference.parameters(), **settings)
        targets = [reference.self_attn["q_proj"].weight, reference.mlp["up_proj"].weight]
        for step in range(5):
            optimizer.zero_grad()
            adam.zero_grad()
            inputs = torch.tensor([0, 2, 4])
            wrapped(inputs).square().sum().backward()
            reference(inputs).square().sum().backward()
            before = [param.detach().clone() for param in targets]
            if step % 2 == 0:
                anchors = before
            adam.step()
            with torch.no_grad():
                for param, previous, anchor in zip(targets, before, anchors, strict=True):
                    param.copy_(previous + explicit_project(anchor, param - previous, 3))
            optimizer.step()
            with FSDP.summon_full_params(wrapped):
                for actual, expected in zip(wrapped.parameters(), reference.parameters(), strict=True):
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    finally:
        dist.destroy_process_group()


def test_real_fsdp_shards_match_unsharded_reference(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        mp.start_processes(_fsdp_worker, args=(str(tmp_path / "gloo"),), nprocs=2,
                           join=True, start_method="fork")
    finally:
        torch.set_num_threads(threads)
