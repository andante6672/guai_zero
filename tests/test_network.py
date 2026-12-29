from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from guai_zero.encoder.features import ACTION_DIM, STATE_DIM
from guai_zero.game import GamePlay


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class NetworkTests(unittest.TestCase):
    def test_policy_mask_excludes_padding_and_value_has_one_entry_per_state(self):
        import torch

        from guai_zero.network import PolicyValueNet

        model = PolicyValueNet(hidden=8)
        states = torch.zeros((2, STATE_DIM))
        actions = torch.zeros((2, 3, ACTION_DIM))
        mask = torch.tensor([[True, False, False], [True, True, False]])
        logits, values = model(states, actions, mask)
        probabilities = logits.softmax(-1)
        self.assertEqual(probabilities.shape, (2, 3))
        self.assertEqual(values.shape, (2,))
        torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(2))
        self.assertTrue(torch.all(probabilities[~mask] == 0))
        self.assertTrue(torch.all(values.abs() <= 1))

    def test_hidden_evaluator_requires_the_acting_players_observation(self):
        from guai_zero.network import NetEvaluator, PolicyValueNet

        env = GamePlay()
        state = env.reset()
        actions = env.get_legal_actions()[:3]
        evaluator = NetEvaluator(PolicyValueNet(hidden=8, reveal=False))
        with self.assertRaisesRegex(ValueError, "requires a player observation"):
            evaluator(state, actions)
        with self.assertRaisesRegex(ValueError, "acting player"):
            evaluator(env.observe(player=1), actions)
        probabilities, value = evaluator(env.observe(), actions)
        self.assertEqual(probabilities.shape, (3,))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=6)
        self.assertTrue(-1 <= value <= 1)

    def test_hidden_policy_ignores_a_swap_of_unseen_hands(self):
        from guai_zero.network import NetEvaluator, PolicyValueNet

        env = GamePlay()
        state = env.reset(seed=17, leader=0)
        observation = env.observe()
        actions = env.get_legal_actions()
        evaluator = NetEvaluator(PolicyValueNet(hidden=8, reveal=False))
        policy, value = evaluator(observation, actions)

        hand_1, hand_2 = state.hands[1:3]
        self.assertNotEqual(hand_1, hand_2)
        env.cur_state = replace(state, hands=(state.hands[0], hand_2, hand_1, *state.hands[3:]))
        self.assertEqual(env.observe(), observation)
        self.assertEqual(env.get_legal_actions(), actions)
        swapped_policy, swapped_value = evaluator(env.observe(), env.get_legal_actions())
        np.testing.assert_array_equal(swapped_policy, policy)
        self.assertEqual(swapped_value, value)

    def test_checkpoint_preserves_network_mode_size_and_predictions(self):
        from guai_zero.network import NetEvaluator, PolicyValueNet, load_checkpoint, save_checkpoint

        env = GamePlay()
        env.reset()
        observation = env.observe()
        actions = env.get_legal_actions()[:3]
        model = PolicyValueNet(hidden=8, reveal=False)
        expected_policy, expected_value = NetEvaluator(model)(observation, actions)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "network.pt"
            save_checkpoint(checkpoint, model)
            restored = load_checkpoint(checkpoint)
        self.assertEqual(restored.hidden, 8)
        self.assertFalse(restored.reveal)
        policy, value = NetEvaluator(restored)(observation, actions)
        np.testing.assert_array_equal(policy, expected_policy)
        self.assertEqual(value, expected_value)

    def test_split_policy_bias_preserves_initial_predictions_and_round_trips(self):
        import torch
        from guai_zero.network import NetEvaluator, PolicyValueNet, load_checkpoint, save_checkpoint
        from tests.fixtures import last_card_state

        env = GamePlay()
        env.cur_state = last_card_state(env.engine)
        obs, moves = env.observe(), env.get_legal_actions()
        model = PolicyValueNet(hidden=8, reveal=False)
        before, value = NetEvaluator(model)(obs, moves)
        model.split_policy_bias()
        after, new_value = NetEvaluator(model)(obs, moves)
        np.testing.assert_allclose(before, after, atol=1e-6)
        self.assertEqual(value, new_value)
        with torch.no_grad():
            model.policy_bias.weight[2].add_(1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "split.pt"
            save_checkpoint(path, model)
            restored = load_checkpoint(path)
        self.assertFalse(restored.reveal)
        torch.testing.assert_close(model.policy_bias.weight, restored.policy_bias.weight)
        np.testing.assert_array_equal(NetEvaluator(model)(obs, moves)[0],
                                      NetEvaluator(restored)(obs, moves)[0])

    def test_table_context_routes_bias_without_filtering_candidate_actions(self):
        import torch
        from guai_zero.encoder.features import observation_features
        from guai_zero.network import PolicyValueNet

        env = GamePlay()
        env.reset(leader=3)
        obs = env.observe()
        states = torch.from_numpy(np.stack([
            observation_features(replace(obs, last_non_pass_player=last)) for last in (-1, 5, 0)
        ]))
        model = PolicyValueNet(hidden=8, reveal=False)
        model.split_policy_bias()
        actions = torch.zeros(3, 2, ACTION_DIM)
        mask = torch.tensor([[True, False], [True, True], [True, True]])
        initial, values = model(states, actions, mask)
        with torch.no_grad():
            model.policy_bias.bias.add_(torch.tensor([1., 2., 3.]))
        changed, new_values = model(states, actions, mask)
        torch.testing.assert_close(changed[:, 0] - initial[:, 0], torch.tensor([1., 2., 3.]))
        torch.testing.assert_close(new_values, values)
        self.assertEqual((changed.softmax(1) > 0).tolist(), mask.tolist())
