from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class PolicyConsensusTests(unittest.TestCase):
    def test_mean_can_choose_a_move_without_a_first_place_vote(self):
        from benchmarks.arena.policy_consensus import alternatives, mean_choice

        parent = np.array([0.6, 0.1, 0.3])
        policies = np.array([[0.55, 0.05, 0.4], [0.05, 0.55, 0.4]])
        changes = list(alternatives(parent, policies))
        self.assertEqual([(c["index"], c["votes"], c["mean"]) for c in changes],
                         [(1, 1, False), (2, 0, True)])
        self.assertEqual(mean_choice([[0.75, 0.25], [0.25, 0.75]]), 0)

    def test_repeated_votes_are_merged_and_relative_shifts_are_counted_separately(self):
        from benchmarks.arena.policy_consensus import alternatives

        policies = np.array([[0.2, 0.8], [0.4, 0.6], [0.55, 0.45], [0.9, 0.1]])
        change, = alternatives(np.array([0.6, 0.4]), policies)
        self.assertEqual((change["votes"], change["support"], change["oppose"]), (2, 3, 1))
        np.testing.assert_allclose(change["shift"], [0.8, 0.4, 0.1, -0.6])

    def test_audit_weights_contributing_deals_equally(self):
        from benchmarks.arena.policy_consensus import audit_summary

        def row(deltas):
            changes = [dict(shift=[1] * 4 + [-0.5] * 4, votes=1, mean=False,
                            support=4, oppose=4, delta=d) for d in deltas]
            return {"rule": [{"counts": {}, "changes": changes}]}

        groups = audit_summary([row([3, 3]), row([-3]), row([])], ("rule",))["groups"]
        self.assertEqual(groups["mixed"], groups["four_positive"])
        self.assertEqual(groups["mixed"]["deal_mean"][0], 0)
        self.assertEqual(groups["mixed"]["per_change"], 1)

    def test_arena_pairs_sides_and_models_before_bootstrap(self):
        from benchmarks.arena.policy_consensus import arena_summary, MEMBERS, GROUPS

        rows = []
        for offset in (-3, 3):
            scores = {f"{key}:{opp}": [offset + gain - 1, offset + gain + 1]
                      for opp in ("parent", "rule", "history")
                      for key in ("parent", *MEMBERS, *GROUPS)
                      for gain in [2 if key in MEMBERS else 1 if key == "mean" and opp == "rule" else 0]}
            rows.append({"scores": scores})
        pool = arena_summary(rows)["pool"]
        self.assertEqual(pool["vs_individuals"], [-1.5] * 3)
        self.assertEqual(pool["vs_parent"], [0.5] * 3)
