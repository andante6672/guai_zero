import unittest

import numpy as np

from guai_zero.game import Action, GameEngine
from guai_zero.mcts import MCTS

from tests.fixtures import cards, last_card_state


class MCTSTests(unittest.TestCase):
    def setUp(self):
        self.engine = GameEngine()

    def test_visits_align_to_legal_actions_and_normalize(self):
        state = last_card_state(self.engine)
        search = MCTS(self.engine, n_sims=12)
        actions, visits = search.run(state)
        self.assertEqual(actions, self.engine.get_legal_actions(state))
        self.assertAlmostEqual(float(visits.sum()), 1)
        self.assertEqual(actions[int(np.argmax(visits))], Action.from_cards(cards("BJ")))

    def test_terminal_root_is_not_evaluated(self):
        state = self.engine.apply_action(last_card_state(self.engine), Action.from_cards(cards("BJ")))

        def evaluator(*args):
            self.fail("Terminal positions have an exact value")

        actions, visits = MCTS(self.engine, evaluator, n_sims=2).run(state)
        self.assertEqual(actions, [])
        self.assertEqual(visits.size, 0)

    def test_rejects_negative_priors(self):
        def evaluator(state, actions):
            return np.full(len(actions), -1.0), 0.0

        with self.assertRaisesRegex(ValueError, "Evaluator returned invalid"):
            MCTS(self.engine, evaluator, n_sims=2).run(last_card_state(self.engine))

    def test_solved_leaf_is_reused_without_expanding_or_flipping_team_zero_value(self):
        state = last_card_state(self.engine)
        evaluations = []
        proofs = []

        def evaluator(position, actions):
            evaluations.append(position)
            return np.array([0.0, 1.0]), 0.0

        def solve_leaf(position):
            proofs.append(position)
            self.assertEqual(position.team(), 1)
            return 0.5

        actions, visits = MCTS(self.engine, evaluator, n_sims=64).run(state, solve_leaf=solve_leaf)
        self.assertTrue(actions[1].is_pass)
        np.testing.assert_array_equal(visits, [0, 1])
        self.assertEqual(evaluations, [state])
        self.assertEqual(len(proofs), 1)

    def test_value_does_not_flip_on_a_same_team_turn(self):
        hands = [cards(hand) for hand in ("S3 D10", "", "C4 S2", "H9", "H5", "CK")]
        state = self.engine.from_hands(hands, finish_order=(1,))
        action = Action.from_cards(cards("D10"))
        child = self.engine.apply_action(state, action)
        self.assertEqual(child.curr_player, 2)
        self.assertEqual(child.team(), state.team())
        self.assertEqual(MCTS(self.engine, n_sims=256).best_move(state), action)
