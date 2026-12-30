from importlib.util import find_spec
import unittest

import numpy as np

from guai_zero.game import Action, PASS
from tests.fixtures import cards


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class PassArenaTests(unittest.TestCase):
    def setUp(self):
        self.a = Action.from_cards(cards("H7"))
        self.b = Action.from_cards(cards("C7"))

    def test_grouping_preserves_best_physical_card_and_does_not_require_pass_last(self):
        from benchmarks.arena.pass_arena import choices

        for i in range(3):
            moves = [self.a, self.b]
            moves.insert(i, PASS)
            probs = np.insert([.26, .33], i, .41)
            original = probs.copy()
            self.assertEqual(choices(moves, probs), (PASS, self.b))
            np.testing.assert_array_equal(probs, original)

    def test_no_change_on_lead_forced_move_tie_and_confident_pass(self):
        from benchmarks.arena.pass_arena import choices

        for moves, weights, expected in (
            ([self.a, self.b], [.2, .8], self.b),
            ([PASS], [1.], PASS),
            ([self.a, PASS], [.5, .5], self.a),
            ([self.a, self.b, PASS], [.25, .25, .5], PASS),
            ([PASS, self.a, self.b], [.7, .2, .1], PASS),
            ([self.a, self.b, PASS], [.49, .11, .40], self.a),
        ):
            self.assertEqual(choices(moves, np.array(weights)), (expected, expected))

    def test_deal_is_bootstrap_unit_and_reference_is_not_in_pool(self):
        from benchmarks.arena.pass_arena import summarize

        def pair(x):
            return [dict(side=side, margin=m, head=side, counts=dict(lead=1))
                    for side, m in enumerate((x, 0))]

        def matches(x):
            return {"direct": pair(x), "mass/h0": pair(x), "flat/h0": pair(1),
                    "mass/h1": pair(3), "flat/h1": pair(1),
                    "mass/reference": pair(-8), "flat/reference": pair(8)}

        row = dict(results={"901": matches(5), "907": matches(3)})
        report = summarize([row])
        self.assertEqual(report["combined"]["direct"], [2., 2., 2.])
        self.assertEqual(report["combined"]["gain/pool"], [1.25, 1.25, 1.25])
        self.assertEqual(report["by_seed"]["901"]["gain/h0"][0], 2.)
        self.assertEqual(report["counts"]["direct"]["lead"], 4)

    def test_holdout_has_its_own_paired_comparison(self):
        from benchmarks.arena.pass_arena import summarize

        row = dict(results={"901": {f"{method}/h2": [
            dict(side=i, margin=m, head=i, counts={}) for i in range(2)]
            for method, m in (("mass", 1), ("flat", -1))}})
        result = summarize([row])["combined"]
        self.assertEqual(result["gain/h2"], [2., 2., 2.])
        self.assertNotIn("gain/pool", result)

    def test_pass_head_is_compared_to_mass_on_identical_training_splits(self):
        from benchmarks.arena.pass_arena import check_pass_training, summarize

        base = dict(data="deals", train=[1], validation=[2], remaining_hand=True, epochs=8, lr=.001)
        controls = [dict(base, runs={seed: []}) for seed in ("901", "907")]
        student = dict(base, runs={"901": [], "907": []}, pass_head=True)
        check_pass_training(student, controls)
        for change in (dict(validation=[3]), dict(epochs=4), dict(runs={"901": []}), dict(pass_head=False)):
            with self.assertRaises(ValueError):
                check_pass_training({**student, **change}, controls)
        row = dict(results={"901": {f"{method}/h2": [
            dict(side=i, margin=m, head=i, counts={}) for i in range(2)]
            for method, m in (("mass", -1), ("head", 1))}})
        self.assertEqual(summarize([row])["combined"]["gain/h2"], [2., 2., 2.])
