import unittest

from guai_zero.game import GamePlay, PASS


class GamePlayTests(unittest.TestCase):
    def test_observation_only_exposes_viewers_hand_and_public_events(self):
        game = GamePlay()
        state = game.reset(seed=8)
        action = game.get_legal_actions()[0]
        after = game.step(action)
        view = game.observe(player=2)
        self.assertIs(view.hand, state.hands[2])
        self.assertEqual(view.sizes, after.sizes())
        self.assertEqual(view.history, ((0, action),))
        self.assertEqual(view.curr_player, after.curr_player)
        self.assertFalse(hasattr(view, "hands"))

    def test_rejected_action_leaves_state_and_history_unchanged(self):
        game = GamePlay()
        initial = game.reset()
        with self.assertRaises(ValueError):
            game.step(PASS)
        self.assertIs(game.cur_state, initial)
        self.assertEqual(game.history, [])

    def test_reset_clears_history_and_restores_a_new_deal(self):
        game = GamePlay()
        initial = game.reset(seed=9, leader=3)
        game.step(game.get_legal_actions()[0])
        self.assertEqual(game.reset(seed=9, leader=3), initial)
        self.assertEqual(game.observe().history, ())
