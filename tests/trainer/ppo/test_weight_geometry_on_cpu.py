"""Analytic checks for full-weight spectral and left-subspace geometry."""

import math
import unittest

import torch

from experiments.continual.measure_weight_geometry import compare, decompose


class WeightGeometryTest(unittest.TestCase):
    def test_known_rotation_and_scaling(self):
        # Exercise both smaller-Gram branches with a known 30-degree rotation.
        for transpose in (False, True):
            with self.subTest(transpose=transpose):
                weight = torch.tensor([[4., 0.], [0., 2.], [0., 0.]], dtype=torch.float64)
                if transpose:
                    weight = weight.T
                angle = math.pi / 6
                rotation = torch.eye(weight.shape[0], dtype=torch.float64)
                rotation[0, 0] = rotation[1, 1] = math.cos(angle)
                rotation[0, 1], rotation[1, 0] = -math.sin(angle), math.sin(angle)
                initial_s, initial_u, _ = decompose(weight, 1)
                current_s, current_u, _ = decompose(1.25 * rotation @ weight, 1)
                result = compare(initial_s, initial_u, current_s, current_u)
                self.assertAlmostEqual(result["nss"], .25, places=12)
                self.assertAlmostEqual(result["max_principal_angle_deg"], 30, places=10)

    def test_right_rotation_preserves_left_subspace_and_spectrum(self):
        weight = torch.tensor([[4., 0.], [0., 2.], [0., 0.]], dtype=torch.float64)
        right = torch.tensor([[0., -1.], [1., 0.]], dtype=torch.float64)
        a, u, _ = decompose(weight, 1)
        b, v, _ = decompose(weight @ right, 1)
        result = compare(a, u, b, v)
        self.assertAlmostEqual(result["nss"], 0, places=12)
        self.assertAlmostEqual(result["max_principal_angle_deg"], 0, places=10)

    def test_matches_direct_svd(self):
        torch.manual_seed(42)
        for shape in ((12, 7), (7, 12)):
            weight = torch.randn(*shape, dtype=torch.float64)
            s, u, _ = decompose(weight, 3)
            reference_u, reference_s, _ = torch.linalg.svd(weight, full_matrices=False)
            torch.testing.assert_close(s, reference_s, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(u @ u.T, reference_u[:, :3] @ reference_u[:, :3].T,
                                       atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
