"""CPU integration checks for parallel reward scoring and ordered collection."""

import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import ray
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.ppo.reward import collect_reward_tasks, get_custom_reward_fn, launch_reward_tasks
from verl.workers.reward_manager.naive import NaiveRewardManager


class OrderedReward:
    def __call__(self, data, return_dict=True):
        ids = data.batch["responses"][:, 0]
        # Force the first slice to finish after the second slice.
        if ids[0] == 0:
            time.sleep(0.2)
        return {
            "reward_tensor": data.batch["responses"].float(),
            "reward_extra_info": {
                "sample_id": ids.tolist(),
                "worker_pid": [os.getpid()] * len(data),
                "native_threads": [os.environ.get("OMP_NUM_THREADS")] * len(data),
            },
        }


class CodeTokenizer:
    eos_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        return f"```python\nprint({int(ids[0])})\n```"


@pytest.fixture(scope="module")
def ray_runtime():
    ray.init(num_cpus=2, include_dashboard=False)
    yield
    ray.shutdown()


def make_batch(size):
    return DataProto.from_dict(
        tensors={"responses": torch.arange(size * 2).reshape(size, 2)},
        non_tensors={"sample": np.arange(size)},
    )


@pytest.mark.parametrize("size,workers", [(5, 2), (1, 2), (4, 1), (7, 3)])
def test_parallel_rewards_match_serial_and_preserve_order(ray_runtime, size, workers):
    batch = make_batch(size)
    expected = OrderedReward()(batch)
    futures = launch_reward_tasks(batch, OrderedReward(), workers)
    scores, extras = collect_reward_tasks(futures)
    torch.testing.assert_close(scores, expected["reward_tensor"])
    assert extras["sample_id"] == expected["reward_extra_info"]["sample_id"]
    assert len(futures) <= workers
    assert all(pid != os.getpid() for pid in extras["worker_pid"])
    assert extras["native_threads"] == ["1"] * size


def test_launch_does_not_wait_for_scoring(ray_runtime):
    # Hold all Ray CPUs so neither scoring task can start. Launch must return
    # while GPU-side work could run; collection waits only at the reward barrier.
    @ray.remote(num_cpus=2)
    class CpuReservation:
        def ready(self):
            return True

    reservation = CpuReservation.remote()
    assert ray.get(reservation.ready.remote(), timeout=30)
    try:
        futures = launch_reward_tasks(make_batch(4), OrderedReward(), 2)
        ready, _ = ray.wait(futures, timeout=0)
        assert ready == []
    finally:
        ray.kill(reservation)
    scores, _ = collect_reward_tasks(futures)
    torch.testing.assert_close(scores, make_batch(4).batch["responses"].float())


def test_custom_code_scorer_parallel_matches_serial(ray_runtime, monkeypatch):
    monkeypatch.setenv("CODE_REWARD_MAX_CONCURRENCY", "1")
    config = OmegaConf.create(
        {
            "custom_reward_function": {
                "path": str(__import__("pathlib").Path(__import__("verl").__file__).parent / "utils/reward_score/feedback/__init__.py"),
                "name": "compute_score",
            }
        }
    )
    reward_fn = NaiveRewardManager(CodeTokenizer(), 0, get_custom_reward_fn(config))
    ground_truth = json.dumps(
        {
            "testtype": "stdin",
            "inputs": [""],
            "outputs": ["42"],
            "time_limit": 1,
        }
    )
    batch = DataProto.from_dict(
        tensors={
            "prompts": torch.ones(3, 1, dtype=torch.long),
            "responses": torch.tensor([[42, 0], [43, 0], [42, 0]]),
            "attention_mask": torch.ones(3, 3, dtype=torch.long),
        },
        non_tensors={
            "data_source": np.array(["code"] * 3, dtype=object),
            "reward_model": np.array([{"ground_truth": ground_truth} for _ in range(3)], dtype=object),
            "extra_info": np.array([{"split": "train"} for _ in range(3)], dtype=object),
        },
    )
    expected = reward_fn(batch)
    scores, extras = collect_reward_tasks(launch_reward_tasks(batch, reward_fn, 2))
    torch.testing.assert_close(scores, expected["reward_tensor"])
    assert extras == dict(expected["reward_extra_info"])
    assert scores[:, -1].tolist() == [1.0, 0.0, 1.0]


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_invalid_worker_count_rejected(workers):
    with pytest.raises(ValueError, match="positive integer"):
        launch_reward_tasks(make_batch(2), OrderedReward(), workers)


def test_empty_batch_rejected():
    with pytest.raises(ValueError, match="empty batch"):
        launch_reward_tasks(make_batch(0), OrderedReward())


def test_failed_reward_cancels_remaining_tasks():
    futures = [object(), object()]
    with (
        patch("verl.trainer.ppo.reward.ray.get", side_effect=RuntimeError("scoring failed")),
        patch("verl.trainer.ppo.reward.ray.cancel") as cancel,
    ):
        with pytest.raises(RuntimeError, match="scoring failed"):
            collect_reward_tasks(futures)
    assert [call.args[0] for call in cancel.call_args_list] == futures
