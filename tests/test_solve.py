from pathlib import Path
import unittest

from guai_zero.game import Action, Card, GameEngine, Rank, Suit
from guai_zero.solve import load_endgame, parse_card, solve_exact

from tests.fixtures import cards, last_card_state


class SolverTests(unittest.TestCase):
    def test_parse_card_accepts_ascii_and_suit_symbols(self):
        self.assertEqual(parse_card("h10"), Card(Rank.TEN, Suit.HEART))
        self.assertEqual(parse_card("♦A"), Card(Rank.ACE, Suit.DIAMOND))
        self.assertEqual(parse_card("BJ"), Card(Rank.BIG_JOKER))
        with self.assertRaisesRegex(ValueError, "suited card"):
            parse_card("10")

    def test_loaded_example_has_the_expected_one_move_solution(self):
        path = Path(__file__).resolve().parents[1] / "data/endgames/six_player_last_cards.json"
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
