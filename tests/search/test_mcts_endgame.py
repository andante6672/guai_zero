from argparse import ArgumentParser
from contextlib import redirect_stderr
from io import StringIO
import unittest
from unittest.mock import Mock, patch

import numpy as np

from guai_zero.endgame.exact import ExactSearchBudgetExceeded, RootProof, solve_exact
from guai_zero.game import Action, GameEngine, GameState, PASS
from guai_zero.mcts import MCTS
from guai_zero.mcts.endgame import (
    ExactEndgameSearch,
    ExactLeafSolver,
    add_endgame_option,
    configure_endgame_search,
)

from tests.fixtures import cards, last_card_state


class ExactEndgameSearchTests(unittest.TestCase):
    def setUp(self):
        self.engine = GameEngine()
        self.fallback = Mock(spec=MCTS)
        self.fallback.engine = self.engine

    def test_exact_policy_overrides_mcts_even_with_selfplay_noise(self):
        state = last_card_state(self.engine)
        search = ExactEndgameSearch(self.fallback)
        actions, policy = search.run(state, add_noise=True)
        self.assertEqual(actions, self.engine.get_legal_actions(state))
        np.testing.assert_array_equal(policy, [1, 0])
        self.assertEqual((search.solved, search.attempted), (1, 1))
        self.fallback.run.assert_not_called()

    def test_budget_failure_preserves_original_search_and_noise(self):
        state = last_card_state(self.engine)
        self.fallback.run.return_value = ([PASS], np.array([1], dtype=np.float32))
        search = ExactEndgameSearch(self.fallback, max_nodes=1)
        actions, policy = search.run(state, add_noise=True)
        self.assertEqual(actions, [PASS])
        np.testing.assert_array_equal(policy, [1])
        self.fallback.run.assert_called_once_with(state, add_noise=True)
        self.assertEqual((search.solved, search.attempted), (0, 1))

    def test_known_ties_share_policy_mass_when_collected(self):
        hands = [cards(hand) for hand in ("BJ BJ", "S4", "", "H8", "", "DA")]
        state = self.engine.from_hands(hands, finish_order=(2, 4))
        search = ExactEndgameSearch(self.fallback, collect_ties=True)
        actions, policy = search.run(state)
        self.assertEqual(actions, [Action.from_cards(cards("BJ")), Action.from_cards(cards("BJ BJ"))])
        np.testing.assert_array_equal(policy, [0.5, 0.5])
        self.fallback.run.assert_not_called()

    def test_exhausted_extra_tie_budget_keeps_a_certified_move(self):
        hands = [cards(hand) for hand in ("BJ BJ", "S4", "", "H8", "", "DA")]
        state = self.engine.from_hands(hands, finish_order=(2, 4))
        initial_proof = solve_exact(self.engine, state)
        search = ExactEndgameSearch(self.fallback, max_nodes=initial_proof.visited, collect_ties=True)
        actions, policy = search.run(state)
        self.assertEqual(actions[int(np.argmax(policy))], initial_proof.line[0][1])
        np.testing.assert_array_equal(policy, [1, 0])
        self.fallback.run.assert_not_called()

    def test_full_deal_ignores_exact_solver(self):
        state = self.engine.create_initial_state(seed=17)
        self.fallback.run.return_value = ([PASS], np.array([1], dtype=np.float32))
        search = ExactEndgameSearch(self.fallback)
        search.run(state)
        self.fallback.run.assert_called_once_with(state, add_noise=False)
        self.assertEqual(search.attempted, 0)

    def test_option_budget_defaults_and_validation(self):
        parser = ArgumentParser()
        add_endgame_option(parser)
        self.assertIsNone(parser.parse_args([]).exact_endgame)
        self.assertEqual(parser.parse_args(["--exact-endgame"]).exact_endgame, 6000)
        self.assertEqual(parser.parse_args(["--exact-endgame", "200"]).exact_endgame, 200)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["--exact-endgame", "0"])

    def test_card_option_enables_takeover_and_preserves_base_budget(self):
        parser = ArgumentParser()
        add_endgame_option(parser)
        self.assertIs(configure_endgame_search(self.fallback, parser.parse_args([])), self.fallback)
        for limit in (12, 14, 16):
            with self.subTest(limit=limit):
                args = parser.parse_args(["--exact-endgame-cards", str(limit)])
                search = configure_endgame_search(self.fallback, args)
                self.assertEqual((search.max_cards, search.max_nodes), (limit, 6000))
        args = parser.parse_args(["--exact-endgame", "200", "--exact-endgame-cards", "16"])
        search = configure_endgame_search(self.fallback, args, collect_ties=True)
        self.assertEqual((search.max_cards, search.max_nodes), (16, 200))
        self.assertTrue(search.collect_ties)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["--exact-endgame-cards", "13"])

    def test_card_and_action_limits_select_the_expected_solver_and_budget(self):
        candidates = [Action.from_cards([card]) for card in cards("S3 S4 S5 S6 S7 S8 S9 S10 SJ SQ SK SA S2")]
        cases = (
            (12, 12, 12, "base"),
            (12, 13, 2, "mcts"),
            (14, 13, 2, "early"),
            (14, 14, 10, "early"),
            (14, 14, 11, "mcts"),
            (14, 15, 2, "mcts"),
            (16, 12, 12, "base"),
            (16, 12, 13, "mcts"),
            (16, 15, 10, "early"),
            (16, 16, 10, "early"),
            (16, 16, 11, "mcts"),
            (16, 17, 2, "mcts"),
        )
        for limit, remaining, count, expected in cases:
            with self.subTest(limit=limit, remaining=remaining, actions=count):
                self.fallback.reset_mock()
                self.fallback.run.return_value = ([PASS], np.array([1], dtype=np.float32))
                state = Mock(spec=GameState, terminal=False)
                state.sizes.return_value = (remaining,)
                actions = candidates[:count]
                search = ExactEndgameSearch(self.fallback, max_nodes=200, max_cards=limit, collect_ties=True)
                with (
                    patch.object(self.engine, "get_legal_actions", return_value=actions),
                    patch("guai_zero.mcts.endgame.exact_root_actions", return_value={actions[0]}) as base,
                    patch("guai_zero.mcts.endgame.solve_root_alpha_beta",
                          return_value=RootProof(8, actions[0], 2)) as early,
                ):
                    search.run(state)
                if expected == "base":
                    base.assert_called_once_with(self.engine, state, actions, max_nodes=200, collect_ties=True)
                else:
                    base.assert_not_called()
                if expected == "early":
                    early.assert_called_once_with(self.engine, state, max_nodes=9000)
                else:
                    early.assert_not_called()
                if expected == "mcts":
                    self.fallback.run.assert_called_once_with(state, add_noise=False)
                    self.assertEqual(search.attempted, 0)
                else:
                    self.fallback.run.assert_not_called()
                    self.assertEqual((search.solved, search.attempted), (1, 1))

    def test_early_takeover_certifies_a_move_and_falls_back_on_budget_failure(self):
        hands = [cards(hand) for hand in ("CK", "H4 D4 S2", "CJ CJ H2", "CK", "S10 S10 SA", "SA S2")]
        state = self.engine.from_hands(hands, leader=2)
        search = ExactEndgameSearch(self.fallback, max_cards=14, collect_ties=True)
        actions, policy = search.run(state, add_noise=True)
        self.assertEqual(actions[int(np.argmax(policy))], Action.from_cards(cards("CJ CJ")))
        self.assertEqual(np.count_nonzero(policy), 1)
        self.fallback.run.assert_not_called()

        self.fallback.run.return_value = (actions, np.full(len(actions), 1 / len(actions)))
        with patch("guai_zero.mcts.endgame.solve_root_alpha_beta", side_effect=ExactSearchBudgetExceeded):
            actions, policy = search.run(state, add_noise=True)
        self.fallback.run.assert_called_once_with(state, add_noise=True)
        np.testing.assert_array_equal(policy, self.fallback.run.return_value[1])
        self.assertEqual((search.solved, search.attempted), (1, 2))

    def test_exact_leaf_score_uses_team_zero_perspective(self):
        hands = [cards(hand) for hand in ("S4", "BJ", "H8", "", "DA", "")]
        state = self.engine.from_hands(hands, leader=1, finish_order=(3, 5))
        solve_leaf = ExactLeafSolver(self.engine, max_nodes=8, max_nodes_per_leaf=4)
        self.assertEqual(solve_leaf(state), -1.0)
        self.assertEqual((solve_leaf.attempted, solve_leaf.solved, solve_leaf.visited), (1, 1, 2))

    def test_failed_exact_leaves_use_only_their_share_of_the_budget(self):
        state = last_card_state(self.engine)
        solve_leaf = ExactLeafSolver(self.engine, max_nodes=2, max_nodes_per_leaf=1)
        for _ in range(3):
            self.assertIsNone(solve_leaf(state))
        self.assertEqual((solve_leaf.attempted, solve_leaf.solved, solve_leaf.visited), (2, 0, 2))

    def test_leaf_over_the_card_limit_does_not_consume_budget(self):
        state = last_card_state(self.engine)
        solve_leaf = ExactLeafSolver(self.engine, max_cards=sum(state.sizes()) - 1)
        self.assertIsNone(solve_leaf(state))
        self.assertEqual((solve_leaf.attempted, solve_leaf.solved, solve_leaf.visited), (0, 0, 0))
