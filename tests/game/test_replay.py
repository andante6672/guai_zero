from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from guai_zero.game import GamePlay, PASS
from guai_zero.game.hand_code import decompress_hand
from guai_zero.replay.__main__ import main
from guai_zero.replay.record import check_moves, record
from tests.fixtures import last_card_state


class ReplayTests(TestCase):
    def test_each_step_matches_next_hand_and_table(self):
        game = record(17)
        steps = game["steps"]
        self.assertEqual(steps[0]["seat"], 0)
        self.assertEqual(sum(len(h) for h in steps[0]["hands"]), 162)
        self.assertTrue(any(s["exhaustive"] for s in steps))
        for s, following in zip(steps, steps[1:]):
            move = s["moves"][s["index"]]
            self.assertEqual(Counter(s["rest"]) + Counter(move[2]), Counter(s["hands"][s["seat"]]))
            self.assertEqual(following["hands"][s["seat"]], s["rest"])
            self.assertEqual(s["next"], following["seat"])
            table = [s["seat"], move] if move[2] else s["table"]
            self.assertEqual(following["table"], None if s["cleared"] else table)
        self.assertEqual(steps[-1]["next"], -1)
        self.assertEqual(game["scores"], (8, 0))

    def test_detects_omitted_duplicate_and_missing_pass_actions(self):
        env = GamePlay()
        state = last_card_state(env.engine)
        hand = decompress_hand(state.hands[state.curr_player])
        moves = env.engine.get_legal_actions(state)
        for bad in ([PASS], moves + [PASS], [m for m in moves if m != PASS]):
            with self.assertRaises(ValueError):
                check_moves(env, state, bad, hand)

    def test_cli_writes_deterministic_standalone_html(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested/game.html"
            args = ["replay", "--seed", "29", "--leader", "2", "--policy", "random", "--out", str(path)]
            with patch("sys.argv", args), redirect_stdout(StringIO()):
                main()
                first = path.read_text(encoding="utf-8")
                main()
            self.assertEqual(path.read_text(encoding="utf-8"), first)
            self.assertNotIn("__GAME__", first)
            self.assertIn('"leader": 2', first)
            self.assertIn("合法动作", first)

    def test_evaluator_controls_only_its_team_and_preserves_candidate_indices(self):
        def evaluator(obs, moves):
            self.assertEqual(obs.player % 2, 1)
            return [0.] * (len(moves) - 1) + [1.], 0.

        game = record(17, evaluator=evaluator, model_team=1)
        for step in game["steps"]:
            if step["seat"] % 2:
                self.assertEqual(step["index"], len(step["moves"]) - 1)
                self.assertEqual(step["probabilities"][step["index"]], 1.)
            else:
                self.assertIsNone(step["probabilities"])
