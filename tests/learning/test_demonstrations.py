from dataclasses import replace
import unittest

from guai_zero.learning.demonstrations import demonstrate
from guai_zero.game import GamePlay


class DemonstrationTests(unittest.TestCase):
    def test_student_executes_but_only_teacher_is_labelled(self):
        from guai_zero.strategy.heuristic import choose

        def disagree(obs, moves):
            teacher = choose(obs, moves)
            return next(move for move in moves if move != teacher)

        rows, info = demonstrate(4, student=disagree, side=1)
        self.assertTrue(rows)
        self.assertEqual(len(rows), len(info["executed"]))
        for row, played in zip(rows, info["executed"]):
            self.assertEqual(row.position.player % 2, 1)
            self.assertEqual(row.policy[played], 0)
            self.assertEqual(row.actions[row.policy.argmax()], choose(row.position, row.actions))

    def test_decisions_replay_a_whole_deal_from_hidden_positions(self):
        rows, info = demonstrate(4)
        self.assertTrue(rows)
        env = GamePlay()
        source = iter(rows)

        def replay(obs, actions):
            if len(actions) == 1:
                return actions[0]
            row = next(source)
            self.assertEqual(row.position, replace(obs, history=()))
            self.assertEqual(row.position.player, row.position.curr_player)
            self.assertEqual(row.actions, tuple(actions))
            self.assertEqual(row.policy.sum(), 1)
            self.assertEqual(row.policy.max(), 1)
            return actions[int(row.policy.argmax())]

        self.assertEqual(env.run_episode(replay, 4, 4), info["scores"])
        self.assertIsNone(next(source, None))
        self.assertEqual(info["choices"], len(rows))
        self.assertEqual(info["turns"], len(env.history))
        self.assertEqual({row.position.player for row in rows}, set(range(6)))
        for row in rows:
            self.assertEqual(row.value, env.cur_state.value(row.position.player % 2))
