import math

import pytest
import torch

from experiments.continual.measure_delta_spectrum import spectrum_metrics


def test_known_singular_values():
    # Bottom half of [4,3,2,1]: sqrt(2^2 + 1^2), not half the energy.
    report = spectrum_metrics(torch.diag(torch.tensor([1., 4., 2., 3.])))
    assert report["delta_norm"] == pytest.approx(math.sqrt(30))
    assert report["tail_norm"] == pytest.approx(math.sqrt(5))
    assert report["tail_energy_fraction"] == pytest.approx(1 / 6)
    assert report["stable_rank"] == pytest.approx(30 / 16)
    assert report["singular_values"] == pytest.approx([4, 3, 2, 1])


def test_zero_rectangular_update():
    report = spectrum_metrics(torch.zeros(3, 5))
    assert report["rank_slots"] == 3
    assert report["tail_slots"] == 1
    assert report["tail_norm"] == report["tail_energy_fraction"] == report["stable_rank"] == 0
