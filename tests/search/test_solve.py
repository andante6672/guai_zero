from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import unittest

from guai_zero.endgame.exact import ExactSearchBudgetExceeded, solve_root_alpha_beta
from guai_zero.game import Action, Card, GameEngine, Rank, Suit
from guai_zero.solve import load_endgame, main, parse_card, solve_exact

from tests.fixtures import cards, last_card_state


class SolverTests(unittest.TestCase):
    def test_parse_card_accepts_ascii_and_suit_symbols(self):
        self.assertEqual(parse_card("h10"), Card(Rank.TEN, Suit.HEART))
        self.assertEqual(parse_card("♦A"), Card(Rank.ACE, Suit.DIAMOND))
        self.assertEqual(parse_card("BJ"), Card(Rank.BIG_JOKER))
        with self.assertRaisesRegex(ValueError, "suited card"):
            parse_card("10")

    def test_loaded_example_has_the_expected_one_move_solution(self):
        path = Path(__file__).resolve().parents[2] / "data/endgames/six_player_last_cards.json"
        engine = GameEngine()
        state = load_endgame(path, engine)
        self.assertEqual(state, last_card_state(engine))
        result = solve_exact(engine, state)
        self.assertEqual(result.line, ((0, Action.from_cards(cards("BJ"))),))
        self.assertEqual(result.final_state.scores, (8, 0))
        self.assertEqual(result.visited, 2)

    def test_exact_search_respects_node_budget(self):
        engine = GameEngine()
        with self.assertRaisesRegex(ValueError, "exceeded 1 positions"):
            solve_exact(engine, last_card_state(engine), max_nodes=1)

    def test_exact_cli_rejects_the_mcts_takeover_range(self):
        with redirect_stderr(StringIO()) as output, self.assertRaises(SystemExit):
            main(["--endgame", "unused.json", "--exact", "--exact-endgame-cards", "14"])
        self.assertIn("cannot be combined with MCTS options", output.getvalue())

    def test_alpha_beta_preserves_the_draw_in_the_thirteen_card_regression(self):
        engine = GameEngine()
        hands = [cards(hand) for hand in ("CK", "H4 D4 S2", "CJ CJ H2", "CK", "S10 S10 SA", "SA S2")]
        state = engine.from_hands(hands, leader=2)
        exhaustive = solve_exact(engine, state)
        proof = solve_root_alpha_beta(engine, state, max_nodes=1500)
        self.assertEqual((proof.margin, proof.action), (0, Action.from_cards(cards("CJ CJ"))))
        self.assertEqual(proof.action, exhaustive.line[0][1])
        self.assertLess(proof.visited, exhaustive.visited)

    def test_alpha_beta_uses_team_zero_scores_and_enforces_its_budget(self):
        engine = GameEngine()
        hands = [cards(hand) for hand in ("S4", "BJ", "H8", "", "DA", "")]
        state = engine.from_hands(hands, leader=1, finish_order=(3, 5))
        with self.assertRaises(ExactSearchBudgetExceeded):
            solve_root_alpha_beta(engine, state, max_nodes=1)
        proof = solve_root_alpha_beta(engine, state, max_nodes=2)
        self.assertEqual((proof.margin, proof.action, proof.visited), (-8, Action.from_cards(cards("BJ")), 2))
