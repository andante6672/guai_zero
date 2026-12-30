import unittest
from unittest.mock import Mock, patch

import numpy as np

from guai_zero.game import Action, GamePlay, Observation, PASS
from guai_zero.mcts import MCTS
from guai_zero.mcts.endgame import ExactEndgameSearch
from guai_zero.selfplay import play_game

from tests.fixtures import cards, last_card_state


class SelfPlayTests(unittest.TestCase):
    def test_hidden_samples_keep_candidate_order_and_acting_team_return(self):
        env = GamePlay()
        initial = env.engine.from_hands(
            [cards(hand) for hand in ("BJ", "S4", "", "H8", "", "DA")],
            leader=5, finish_order=(2, 4), last_player=3, last_action=Action.from_cards(cards("SA")),
        )
        env.cur_state = initial
        winning = Action.from_cards(cards("BJ"))
        teacher = Mock(spec=MCTS)
        teacher.run.side_effect = [
            ([PASS], np.array([1.0], dtype=np.float32)),
            ([winning, PASS], np.array([0.75, 0.25], dtype=np.float32)),
        ]
        with patch.object(env, "reset", return_value=initial):
            samples = play_game(env, teacher, seed=5, reveal=False, exploratory_plies=0)
        self.assertEqual(len(samples), 2)
        for sample in samples:
            self.assertIsInstance(sample.position, Observation)
            self.assertEqual(sample.position.history, ())
        self.assertEqual([(sample.position.player, sample.value) for sample in samples], [(5, -1), (0, 1)])
        self.assertEqual(samples[1].actions, (winning, PASS))
        np.testing.assert_array_equal(samples[1].policy, [0.75, 0.25])

    def test_revealed_sample_keeps_compact_game_state(self):
        env = GamePlay()
        initial = last_card_state(env.engine)
        env.cur_state = initial
        teacher = Mock(spec=MCTS)
        action = Action.from_cards(cards("BJ"))
        teacher.run.return_value = ([action], np.array([1], dtype=np.float32))
        with patch.object(env, "reset", return_value=initial):
            sample, = play_game(env, teacher)
        self.assertIs(sample.position, initial)
        self.assertEqual(sample.actions, (action,))
        self.assertEqual(sample.value, 1)

    def test_exact_endgame_teacher_reaches_the_training_sample(self):
        env = GamePlay()
        initial = last_card_state(env.engine)
        env.cur_state = initial
        fallback = Mock(spec=MCTS)
        fallback.engine = env.engine
        search = ExactEndgameSearch(fallback, collect_ties=True)
        with patch.object(env, "reset", return_value=initial):
            sample, = play_game(env, search)
        self.assertEqual(sample.actions, (Action.from_cards(cards("BJ")), PASS))
        np.testing.assert_array_equal(sample.policy, [1, 0])
        self.assertEqual(sample.value, 1)
        fallback.run.assert_not_called()
