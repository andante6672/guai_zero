from importlib.util import find_spec
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class ResidualGradientTests(unittest.TestCase):
    def test_preserve_negative_gradient_direction_at_fractional_adam_length(self):
        from benchmarks.diagnostics.residual_gradient import matched_update

        update = dict(gradient=[3., -4.], step=[-8., 6.])
        self.assertEqual(matched_update(update, .25), [-1.5, 2.])
        self.assertEqual(update["gradient"], [3., -4.])
        for g in ([0., 0.], [float("nan"), 1.], [1.]):
            with self.assertRaises(ValueError):
                matched_update(dict(update, gradient=g), .25)

    def test_reuse_saved_forward_and_zero_by_side_only_play_raw(self):
        from benchmarks.diagnostics import residual_gradient as probe

        row = dict(seed="901", source="A", deal=32, opponent="rule", matches=dict(rule=[
            dict(zero=1, forward=3, reverse=-5), dict(zero=-2, forward=2, reverse=6)]))
        players = {"901": (None, 0., {})}
        with patch.object(probe.cross, "players", players, create=True), patch.object(probe, "SingletonPolicy"), \
                patch.object(probe.cross, "play_matches", return_value={"rule": [dict(raw=5), dict(raw=0)]}) as play:
            result = probe.evaluate((row, [1.]))
            self.assertEqual(list(play.call_args.args[2]), ["raw"])
        self.assertEqual(result["matches"]["rule"], [dict(zero=1, adam=3, raw=5), dict(zero=-2, adam=2, raw=0)])
        report = probe.summarize([result])
        self.assertEqual(report["raw_minus_adam"], [0.] * 3)
        self.assertEqual(report["raw_minus_zero"], [3.] * 3)
        self.assertEqual(report["adam_minus_zero"], [3.] * 3)
