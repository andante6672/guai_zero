from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class ResidualPcaTests(unittest.TestCase):
    def test_centering_axes_order_and_cumulative_variance(self):
        import torch
        from benchmarks.diagnostics.residual_pca import principal_axes

        x = torch.tensor([[9., 2.], [9., -2.], [8., 0.], [10., 0.]])
        axes, variance = principal_axes(x)
        torch.testing.assert_close(axes.abs(), torch.eye(2).flip(1))
        torch.testing.assert_close(axes.T @ axes, torch.eye(2))
        self.assertEqual(variance, [.8, 1.])
