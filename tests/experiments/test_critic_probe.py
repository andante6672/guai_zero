from dataclasses import replace
from importlib.util import find_spec
import unittest

import numpy as np

from guai_zero.game import GamePlay


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class CriticProbeTests(unittest.TestCase):
    def test_critic_sees_relative_public_seats_and_own_hand(self):
        from benchmarks.diagnostics.critic_probe import features

        game = GamePlay()
        state = game.reset(seed=5)
        obs = replace(game.observe(), last_non_pass_player=5, finish_order=(2, 4),
                      sizes=(12, 15, 0, 9, 0, 4))
        rotated = replace(obs, player=3, curr_player=3, last_non_pass_player=2, finish_order=(5, 1),
                          sizes=(9, 0, 4, 12, 15, 0))
        np.testing.assert_array_equal(features(obs), features(rotated))
        self.assertFalse(np.array_equal(features(obs), features(replace(obs, last_non_pass_player=-1))))
        with self.assertRaises(ValueError):
            features(state)
        with self.assertRaises(ValueError):
            features(game.observe(player=1))

    def test_training_and_holdout_deals_are_disjoint(self):
        from benchmarks.diagnostics.critic_probe import BLOCKS, FIT_START, GAMES, STRIDE, TEST_START

        deals = [start + i * STRIDE + j for start in (FIT_START, TEST_START)
                 for i in range(BLOCKS) for j in range(GAMES)]
        self.assertEqual(len(deals), len(set(deals)))

    def test_metrics_weight_squared_errors_per_decision_and_gradients_per_batch(self):
        from benchmarks.diagnostics.critic_probe import metrics

        vectors = np.array([[1., 2.], [2., 1.], [3., 0.]])
        g = vectors @ vectors.T
        stats = metrics(np.stack([g, g / 4]), np.array([[3., 1.], [2., 1.], [1., 1.]]),
                        np.array([1, 2, 3]))
        np.testing.assert_allclose(stats, [1., 0.5, 0.5, 2., 0.5, 0.25])
