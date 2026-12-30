from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class BranchProbeTests(unittest.TestCase):
    def test_continuation_from_saved_decision_matches_original_suffix(self):
        import torch
        from benchmarks.diagnostics.branch_probe import Trace
        from guai_zero.learning.actor_critic import sample_continuation, sample_game
        from guai_zero.network import NetEvaluator, PolicyValueNet

        torch.manual_seed(3)
        actor = NetEvaluator(PolicyValueNet(hidden=8, reveal=False))
        env = Trace(1)
        rng = np.random.default_rng(19)

        def opponent(obs, moves):
            return moves[len(obs.history) % len(moves)]

        rows = sample_game(env, actor, opponent, seed=12, team=1, rng=rng)
        j = len(rows) // 2
        state = env.cur_state
        alt = env.fork(j)
        self.assertEqual(alt.observe().history, tuple(env.history[:len(alt.history)]))
        self.assertIsNot(alt.history, env.history)
        # Each sampled action in the main run consumes one uniform variate.
        replay = np.random.default_rng(19)
        replay.random(j)
        suffix = sample_continuation(alt, actor, opponent, team=1, rng=replay)
        self.assertEqual(alt.history, env.history)
        self.assertIs(env.cur_state, state)
        self.assertEqual(alt.cur_state, state)
        self.assertEqual(len(suffix), len(rows) - j)
        for old, new in zip(rows[j:], suffix):
            self.assertEqual(new.position, old.position)
            self.assertEqual(new.actions, old.actions)
            self.assertEqual(new.value, old.value)
            np.testing.assert_array_equal(new.policy, old.policy)

    def test_both_estimators_preserve_expected_gradient_including_repeat_draws(self):
        from benchmarks.diagnostics.branch_probe import branch_weights

        # Three possible decisions, two selected. Exact expectation over two iid draws.
        probability = np.array([0.8, 0.2])
        score = np.eye(2) - probability
        reward = np.array([0.25, -1.0])
        expected = (probability * reward) @ score
        actual = np.zeros((2, 2))
        for i, j in np.ndindex(2, 2):
            w = np.array(branch_weights(3, 2, reward[i], reward[j]))
            actual += (2 / 3) * probability[i] * probability[j] * w.T @ score[[i, j]]
        np.testing.assert_allclose(actual, np.stack([expected, expected]))
        self.assertEqual(branch_weights(1, 1, 1, -1), [(2, 1), (0, -1)])

    def test_sparse_control_scales_each_game_at_its_own_positions(self):
        from benchmarks.diagnostics.branch_probe import sparse_weights

        records = [dict(decisions=3, forks=[dict(index=2), dict(index=0)]),
                   dict(decisions=0, forks=[]), dict(decisions=1, forks=[dict(index=0)])]
        weights = sparse_weights(records, np.array([1., 0.5, -1., 0.25]))
        np.testing.assert_array_equal(weights, [1.5, 0., -1.5, 0.25])

    def test_variance_ratio_accounts_for_complete_and_partial_games(self):
        from benchmarks.diagnostics.branch_probe import costs, statistics

        steps = costs(([dict(plies=10, forks=[dict(plies=2), dict(plies=3)])],
                       [dict(plies=14, forks=[])]))
        self.assertEqual(steps, [10, 24, 15, 15, 10])
        x = np.array([[1., 0.], [2., 1.], [3., 2.]])
        vectors = np.stack([x, x / 2, x * 2, x, x])
        result = statistics(vectors @ vectors.transpose(0, 2, 1), np.tile(steps, (3, 1)))
        np.testing.assert_allclose(result[:, 1], [2, 0.5, 8, 2, 2])
        np.testing.assert_allclose(result[:, 2], [4, 1, 16, 4, 4])
        np.testing.assert_allclose(result[:, 3], [1, 0.6, 6, 1.5, 1])

    def test_explicit_advantages_reproduce_policy_gradient_with_game_scaling(self):
        import torch
        from benchmarks.diagnostics.gradient_probe import policy_gradients, weighted_gradients
        from guai_zero.learning.actor_critic import sample_game
        from guai_zero.game import GamePlay
        from guai_zero.network import NetEvaluator, PolicyValueNet

        torch.manual_seed(23)
        model = PolicyValueNet(hidden=8, reveal=False)
        rows = sample_game(GamePlay(), NetEvaluator(model), lambda obs, moves: moves[0],
                           seed=33, team=0, rng=np.random.default_rng(808))
        refs = np.linspace(-1, 1, len(rows), dtype=np.float32)[:, None]
        expected = policy_gradients(model, rows, refs)[1] * len(rows)
        weights = rows[0].value - refs
        actual = weighted_gradients(model, rows, np.hstack([weights, -weights]), 1)
        np.testing.assert_allclose(actual, np.stack([expected, -expected]), atol=1e-6, rtol=1e-5)
