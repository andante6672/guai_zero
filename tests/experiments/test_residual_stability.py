from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class ResidualStabilityTests(unittest.TestCase):
    def test_cosine_uses_disjoint_subsets_only(self):
        import numpy as np
        from benchmarks.diagnostics.residual_stability import agreement

        gradients = np.array([[1, 0], [0, 1]] * 2)
        self.assertAlmostEqual(agreement(gradients, 1), 1 / 3)
        self.assertAlmostEqual(agreement(gradients, 2), 2 / 3)
        with self.assertRaisesRegex(ValueError, "Undefined"):
            agreement(np.array([[1, 0], [-1, 0]] * 2), 2)

    def test_nested_independent_lanes_average_before_length_matching(self):
        import numpy as np
        from benchmarks.diagnostics.residual_stability import directions

        blocks = [[3., 0.], [0., 4.], [0., 2.], [1., 0.]] + [[0., 1.]] * 4
        _, steps = directions(blocks, [4., 0.])
        np.testing.assert_allclose(steps["32/0"], [-1., 0.])
        np.testing.assert_allclose(steps["64/0"], [-.6, -.8])
        np.testing.assert_allclose(steps["128/0"], -np.array([4., 6.]) / np.sqrt(52))
        for size in (32, 64, 128):
            np.testing.assert_allclose(steps[f"{size}/1"], [0., -1.])

    def test_paired_budget_gain_averages_lanes_and_both_sides(self):
        from benchmarks.diagnostics.residual_stability import summarize

        def row(deal, shift):
            pair = [dict(zero=0, **{"32/0": shift, "32/1": 0, "64/0": 1, "64/1": 1,
                                    "128/0": 2, "128/1": 4}) for shift in (shift, 0)]
            return dict(deal=deal, opponent="rule", matches=dict(rule=pair))

        rows = [row(1, 0), row(1, 8), row(2, 4), row(2, 4)]
        report = summarize(rows)
        self.assertEqual(report["deals"], 2)
        self.assertEqual(report["32"]["by_lane"], [2., 0.])
        self.assertEqual(report["64"]["gain"], [1.] * 3)
        self.assertEqual(report["128"]["vs32"], [2.] * 3)
