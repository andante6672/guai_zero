import unittest

import numpy as np

from guai_zero.encoder.features import (
    ACTION_DIM, COMBO_INDEX, N_FACES, STATE_DIM, action_features, observation_features, state_features,
)
from guai_zero.game import Action, ComboType, GamePlay, PASS

from tests.fixtures import cards


class FeatureTests(unittest.TestCase):
    def test_hidden_observation_retains_only_the_viewers_card_counts(self):
        env = GamePlay()
        state = env.reset(seed=2, leader=2)
        hidden = observation_features(env.observe())
        full = state_features(state)
        self.assertEqual(hidden.shape, (STATE_DIM,))
        self.assertEqual(hidden.dtype, np.float32)
        hidden_faces = hidden[:6 * N_FACES].reshape(6, N_FACES)
        full_faces = full[:6 * N_FACES].reshape(6, N_FACES)
        np.testing.assert_array_equal(hidden_faces[2], full_faces[2])
        self.assertAlmostEqual(float(hidden_faces[2].sum()), 9)
        self.assertFalse(hidden_faces[[0, 1, 3, 4, 5]].any())
        np.testing.assert_array_equal(hidden[6 * N_FACES:], full[6 * N_FACES:])

    def test_action_features_encode_exact_physical_cards_and_pass(self):
        action = Action.from_cards(cards("H3 H3 SJ"))
        features = action_features([action, PASS])
        self.assertEqual(features.shape, (2, ACTION_DIM))
        self.assertAlmostEqual(float(features[0, 1]), 2 / 3)
        self.assertAlmostEqual(float(features[0, 52]), 1 / 3)
        self.assertEqual(features[0, N_FACES + COMBO_INDEX[ComboType.TRIPLE]], 1)
        self.assertFalse(features[1, :N_FACES].any())
        self.assertEqual(features[1, N_FACES + COMBO_INDEX[None]], 1)
        self.assertEqual(features[1, -1], 0)
