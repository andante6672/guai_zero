from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from guai_zero.encoder.features import ACTION_DIM, STATE_DIM
from guai_zero.game import Action, GameEngine, PASS
from guai_zero.training_data import Sample

from tests.fixtures import cards, last_card_state


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class TrainTests(unittest.TestCase):
    def setUp(self):
        engine = GameEngine()
        follows = last_card_state(engine)
        leads = engine.from_hands([cards(hand) for hand in ("BJ", "S4", "", "H8", "", "DA")],
                                  finish_order=(2, 4))
        big_joker = Action.from_cards(cards("BJ"))
        self.samples = [
            Sample(follows, (big_joker, PASS), np.array([0.75, 0.25], dtype=np.float32), 1.0),
            Sample(leads, (big_joker,), np.array([1.0], dtype=np.float32), 0.625),
        ]

    def test_batch_pads_only_the_missing_candidate_slots(self):
        from guai_zero.train import make_batch

        states, actions, policy, mask, targets = make_batch(self.samples)
        self.assertEqual(states.shape, (2, STATE_DIM))
        self.assertEqual(actions.shape, (2, 2, ACTION_DIM))
        self.assertEqual(mask.tolist(), [[True, True], [True, False]])
        self.assertEqual(policy.tolist(), [[0.75, 0.25], [1.0, 0.0]])
        self.assertEqual(targets.tolist(), [1.0, 0.625])
        self.assertFalse(actions[1, 1].any())

    def test_one_training_step_updates_parameters_and_saves_checkpoint(self):
        import torch

        from guai_zero.network import PolicyValueNet, load_checkpoint, save_checkpoint
        from guai_zero.train import train

        start = PolicyValueNet(hidden=8)
        with TemporaryDirectory() as directory:
            initial = Path(directory) / "initial.pt"
            output = Path(directory) / "updated.pt"
            save_checkpoint(initial, start)
            with redirect_stdout(StringIO()):
                updated = train(self.samples, output, steps=1, batch_size=2, initial=initial)
            restored = load_checkpoint(output)
        self.assertTrue(any(not torch.equal(before, after) for before, after in
                            zip(start.parameters(), updated.parameters())))
        for in_memory, from_disk in zip(updated.parameters(), restored.parameters()):
            torch.testing.assert_close(in_memory, from_disk)
