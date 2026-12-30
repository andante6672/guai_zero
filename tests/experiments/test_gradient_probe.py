from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class GradientProbeTests(unittest.TestCase):
    def test_same_deal_gradients_cancel_deal_only_returns(self):
        import torch
        from benchmarks.diagnostics.residual_pairs import estimates

        noise = torch.eye(2).unsqueeze(-1)
        scores = torch.tensor([[1., 1., -1., -1.], [0., 0., 1., 1.]])
        original, swapped, x, y = estimates(noise, scores)
        torch.testing.assert_close(original, -swapped)
        self.assertGreater(original.norm().item(), 0.)
        torch.testing.assert_close(x, torch.zeros(2))
        torch.testing.assert_close(y, torch.zeros(2))
        scores[0, 0] = 0.
        original, swapped, x, y = estimates(noise, scores)
        torch.testing.assert_close(original + swapped, x + y)
        self.assertGreater(x[0].item(), 0.)

    def test_return_baselines_do_not_use_the_current_result(self):
        from benchmarks.diagnostics.gradient_probe import references

        rewards = np.arange(20, dtype=float).reshape(5, 4)
        greedy = np.zeros(5)
        labels = np.array([0, 0, 1, 0, 1])
        refs = references(rewards, greedy, labels)
        np.testing.assert_array_equal(refs[0, :, 1], (rewards[1] + rewards[3]) / 2)
        np.testing.assert_array_equal(refs[0, :, 2], [1, 0, 3, 2])
        for i, j in np.ndindex(rewards.shape):
            other = rewards.copy()
            other[i, j] += 100
            np.testing.assert_array_equal(references(other, greedy, labels)[i, j], refs[i, j])

    def test_variance_components_match_vector_calculation(self):
        from benchmarks.diagnostics.gradient_probe import components

        vectors = np.array([[1., 1.], [1., -1.], [3., 1.], [3., -1.]])
        result = components(vectors @ vectors.T, 2)
        self.assertAlmostEqual(result["within"], 2.)
        self.assertAlmostEqual(result["deal"], 1.)
        self.assertAlmostEqual(result["total"], 3.)
        self.assertAlmostEqual(result["same_cos"], 0.4)
        self.assertAlmostEqual(result["fresh_cos"], 3 / np.sqrt(20))

    def test_policy_gradient_matches_training_without_value_gradient_or_weight_change(self):
        import torch
        from benchmarks.diagnostics.gradient_probe import policy_gradients
        from guai_zero.learning.actor_critic import sample_game, update
        from guai_zero.game import GamePlay
        from guai_zero.network import NetEvaluator, PolicyValueNet

        torch.manual_seed(907)
        model = PolicyValueNet(hidden=8, reveal=False)
        rows = sample_game(GamePlay(), NetEvaluator(model), lambda obs, moves: moves[0],
                           seed=13, team=1, rng=np.random.default_rng(42))
        before = [p.detach().clone() for p in model.parameters()]
        gradient = policy_gradients(model, rows, np.zeros((len(rows), 3)))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.)
        vectors = []
        for value_only in (False, True):
            stats = update(model, optimizer, rows, value_only=value_only)
            self.assertLess(stats["grad_norm"], 5.)
            vectors.append(torch.nn.utils.parameters_to_vector([
                p.grad if p.grad is not None else torch.zeros_like(p)
                for name, p in model.named_parameters() if not name.startswith("value_head.")]))
        torch.testing.assert_close(torch.from_numpy(gradient[0]), vectors[0] - vectors[1],
                                   atol=1e-6, rtol=1e-5)
        for previous, current in zip(before, model.parameters()):
            torch.testing.assert_close(previous, current, atol=0, rtol=0)
