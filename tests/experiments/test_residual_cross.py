from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class ResidualCrossTests(unittest.TestCase):
    def test_first_step_uses_reward_ascent_from_zero(self):
        import torch
        from benchmarks.diagnostics.residual_cross import first_step, STEP

        noise = torch.tensor([[[1.], [-1.]]])
        step = first_step(noise, [dict(reward=1.)], [dict(reward=0.)])
        self.assertLess(step["gradient"][0], 0)
        self.assertAlmostEqual(step["step"][0], STEP)
        self.assertAlmostEqual(step["step"][1], -STEP)

    def test_matching_signs_and_evaluation_only_on_the_other_half(self):
        from benchmarks.diagnostics.residual_cross import PAIRS, split_games, cross_jobs, training_opponent

        games = [dict(deal=i, team=i % 2, opponent=training_opponent(i, False)) for i in range(PAIRS)]
        other = [dict(g, deal=g["deal"]+PAIRS) for g in games]
        paired = [g for g in games for _ in range(2)]
        control = [g for pair in zip(games, other) for g in pair]
        self.assertEqual(split_games(paired, control, 0, range(PAIRS)), (games, games, other))
        result = dict(seed="901", A=dict(step=[1]), B=dict(step=[2]), b_positive=other)
        jobs = list(cross_jobs(result, dict(games=paired)))
        self.assertEqual([(source, step, deal) for _, source, step, deal, _ in jobs],
                         [("A", [1], i+PAIRS) for i in range(PAIRS)] + [("B", [2], i) for i in range(PAIRS)])
        control[1] = games[0]
        with self.assertRaisesRegex(ValueError, "deal"):
            split_games(paired, control, 0, range(PAIRS))

    def test_switching_opponents_and_resampling_whole_deals(self):
        from benchmarks.diagnostics.residual_cross import summarize

        def row(deal, change):
            pair = [dict(zero=1, forward=1+change, reverse=-1), dict(zero=-1, forward=-1, reverse=-1)]
            rule = [dict(zero=0, forward=-1, reverse=1)] * 2
            return dict(deal=deal, opponent="history", matches=dict(history=pair, rule=rule))

        rows = [row(1, 4), row(1, 0), row(2, -2), row(2, 6)]
        self.assertEqual(summarize(rows)["forward"], [1.] * 3)
        self.assertEqual(summarize(rows)["direction"], [2.] * 3)
        self.assertEqual(summarize(rows, fixed=True)["direction"], [-2.] * 3)
