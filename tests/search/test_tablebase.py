from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from guai_zero.endgame.exact import exact_score
from guai_zero.game import Action, ComboType, GameEngine, PASS
from guai_zero.solve import main as solve, solve_mcts
from guai_zero.endgame.tablebase import main as build, open_tablebase, state_key
from tests.fixtures import cards, last_card_state


class TablebaseTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test #1.sqlite"
        self.engine = GameEngine()
        self.state = last_card_state(self.engine)

    def test_key_distinguishes_turn_table_and_scoring_context(self):
        state = self.state
        for field, value in dict(
            curr_player=1, last_non_pass_player=3, last_combo_type=ComboType.PAIR,
            last_key_rank_level=2, n_passes=1, finish_order=(4, 2),
            active_players=(0, 1, 2, 3, -1, 5), hands=state.hands[::-1],
        ).items():
            with self.subTest(field=field):
                self.assertNotEqual(state_key(state), state_key(replace(state, **{field: value})))

    def test_reopens_proofs_including_pass_draw_and_negative_margin(self):
        hands = [cards(hand) for hand in ("CK", "H4 D4 S2", "CJ CJ H2", "CK", "S10 S10 SA", "SA S2")]
        draw = self.engine.from_hands(hands, leader=2)
        negative = self.engine.from_hands([cards(hand) for hand in ("S4", "BJ", "H8", "", "DA", "")],
                                          leader=1, finish_order=(3, 5))
        forced_pass = self.engine.from_hands(
            [cards(hand) for hand in ("S4", "BJ", "H8", "", "DA", "")],
            leader=0, finish_order=(3, 5), last_player=5, last_action=Action.from_cards(cards("SA")))
        states = [self.state, draw, negative, forced_pass]
        with open_tablebase(self.path, build=True) as table:
            for state in states:
                table.certify(state, max_nodes=9000)
        with open_tablebase(self.path) as table:
            for state in states:
                with self.subTest(state=state):
                    proof = table.lookup(state)
                    self.assertEqual(proof.margin, exact_score(self.engine, state, max_nodes=200000)[0])
                    child = self.engine.apply_action(state, proof.action)
                    self.assertEqual(proof.margin, exact_score(self.engine, child, max_nodes=200000)[0])
            self.assertEqual(table.lookup(forced_pass).action, PASS)
            self.assertEqual(table.lookup(draw).margin, 0)
            self.assertEqual(table.lookup(negative).margin, -8)

    def test_unknown_and_missing_roots_fall_back_then_retry_preserves_proof(self):
        search = Mock(engine=self.engine)
        search.best_move.return_value = Action.from_cards(cards("BJ"))
        with open_tablebase(self.path, build=True) as table:
            self.assertIsNone(table.certify(self.state, max_nodes=1))
        with open_tablebase(self.path) as table:
            self.assertIsNone(table.lookup(self.state))
            for state in (self.state, replace(self.state, finish_order=(4, 2))):
                self.assertEqual(solve_mcts(search, state, table=table).final_state.scores, (8, 0))
            self.assertEqual(search.best_move.call_count, 2)
        with open_tablebase(self.path, build=True) as table:
            proof = table.certify(self.state, max_nodes=2)
            self.assertEqual(proof.margin, 8)
            self.assertEqual(table.certify(self.state, max_nodes=1), proof)
            search.reset_mock()
            self.assertEqual(solve_mcts(search, self.state, table=table).final_state.scores, (8, 0))
            search.best_move.assert_not_called()

    def test_read_only_open_cannot_create_or_change_database(self):
        with self.assertRaises(sqlite3.OperationalError), open_tablebase(self.path):
            pass
        self.assertFalse(self.path.exists())
        with open_tablebase(self.path, build=True):
            pass
        with open_tablebase(self.path) as table, self.assertRaises(sqlite3.OperationalError):
            table.certify(self.state, max_nodes=2)

    def test_incompatible_version_is_rejected(self):
        with open_tablebase(self.path, build=True) as table:
            table.db.execute("PRAGMA user_version=999")
        for build_mode in (True, False):
            with self.assertRaisesRegex(ValueError, "version"), open_tablebase(self.path, build=build_mode):
                pass

    def test_build_and_solve_example(self):
        example = Path(__file__).resolve().parents[2] / "data/endgames/six_player_last_cards.json"
        with redirect_stdout(StringIO()) as output:
            build(["--db", str(self.path), "--endgame", str(example)])
            solve(["--tablebase", str(self.path), "--endgame", str(example)])
        self.assertIn("Tablebase root: team 0 margin +8", output.getvalue())
        self.assertIn("Scores: (8, 0)", output.getvalue())
