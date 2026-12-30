from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class HeuristicArenaTests(unittest.TestCase):
    def test_paired_sides_and_four_seeds_do_not_overweight_one_family(self):
        from benchmarks.arena.heuristic_arena import summarize

        def games(a, b):
            return [dict(side=side, margin=m, head=side if m >= 0 else 1-side)
                    for side, m in enumerate((a, b))]

        for base, new in (("h0", "h1"), ("h1", "h2")):
            matches = {f"{new}/{base}": games(5, -3),
                       f"{new}/history": games(0, 0), f"{base}/history": games(1, 1)}
            for seed in (901, 907, 911, 919):
                matches[f"{new}/{seed}"] = games(3, 5)
                matches[f"{base}/{seed}"] = games(1, 1)
            row = dict(matches=matches, timings=[(1, 2, 3, 4, 0, 1)])
            result = summarize([row])
            self.assertEqual(result["direct"], [1., 1., 1.])
            self.assertEqual(result["singleton_gain"][0], 3.)
            self.assertEqual(result["history_gain"][0], -1.)
            self.assertEqual(result["pool_gain"], [1., 1., 1.])
