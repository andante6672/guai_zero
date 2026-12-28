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
