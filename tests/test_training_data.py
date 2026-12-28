import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from guai_zero.game import Action, GameEngine, PASS
from guai_zero.training_data import Sample, load_samples, save_samples

from tests.fixtures import cards, last_card_state


class TrainingDataTests(unittest.TestCase):
    def test_sample_file_round_trips_compact_state_actions_and_targets(self):
        original = Sample(last_card_state(GameEngine()), (Action.from_cards(cards("BJ")), PASS),
                          np.array([0.75, 0.25], dtype=np.float32), 1.0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "samples.pkl"
            save_samples(path, [original])
            loaded, = load_samples(path)
        self.assertEqual(loaded.position, original.position)
        self.assertEqual(loaded.actions, original.actions)
        np.testing.assert_array_equal(loaded.policy, original.policy)
        self.assertEqual(loaded.policy.dtype, np.float32)
        self.assertEqual(loaded.value, original.value)

    def test_rejects_empty_or_unknown_sample_format(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "samples.pkl"
            for payload in ((1, []), (999, [None])):
                with self.subTest(version=payload[0]):
                    path.write_bytes(pickle.dumps(payload))
                    with self.assertRaisesRegex(ValueError, "sample file"):
                        load_samples(path)
