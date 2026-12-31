from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class ResidualScaleTests(unittest.TestCase):
    def test_sampling_uses_shared_training_deals_and_excludes_evaluation(self):
        from benchmarks.diagnostics.residual_scale import sample_deals

        with TemporaryDirectory() as directory:
            root = Path(directory)
            groups = {"main": ["901", "907"]}
            for mode, size in (("control", 64), ("paired", 32)):
                folder = root / f"{mode}-main"
                folder.mkdir()
                log = [dict(games=[dict(deal=i * 64 + j) for j in range(size)]) for i in range(8)]
                (folder / "metrics.json").write_text(json.dumps(dict(training={"901": log, "907": log})))
            deals = sample_deals(root, groups, [800])
            self.assertEqual(len(deals), 32)
            self.assertTrue(all(d % 64 < 32 for d in deals))
            self.assertEqual([sum(d // 64 == i for d in deals) for i in range(8)], [4] * 8)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                sample_deals(root, groups, [64])

    def test_gain_and_direction_are_paired_by_deal(self):
        from benchmarks.diagnostics.residual_scale import ARMS, summarize

        def row(base, delta):
            margins = {"0": base}
            for arm in ARMS:
                margins[f"{arm}/0.25"] = base + delta
                margins[f"{arm}/-0.25"] = base - 1
            return dict(margins=margins, changes={"decisions": 10, "control/0.25": 2})

        report = summarize([dict(rows=[row(3, -2), row(-2, 4)]), dict(rows=[row(4, 2), row(-5, 0)])])
        self.assertEqual(report["results"]["paired/0.25"]["gain"], [1.] * 3)
        self.assertEqual(report["direction"]["control"], [2.] * 3)
        self.assertEqual(report["results"]["control/0.25"]["changes"], 8)
        self.assertEqual(report["decisions"], 40)
