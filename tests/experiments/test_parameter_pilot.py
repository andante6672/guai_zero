from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class ParameterPilotTests(unittest.TestCase):
    def test_response_rank_only_freezes_other_weights_despite_inherited_momentum(self):
        import torch
        from benchmarks.training import parameter_pilot as pilot
        from guai_zero.network import PolicyValueNet, load_checkpoint, save_checkpoint

        with TemporaryDirectory() as tmp, patch.object(pilot, "PAIRS", 2), redirect_stdout(StringIO()):
            root = Path(tmp)
            base = root / "base.pt"
            torch.manual_seed(12)
            save_checkpoint(base, PolicyValueNet(8, reveal=False))
            args = Namespace(parent=base, history=base, out=root, train_start=13,
                             rounds=1, distinct_deals=True)
            pilot.fit(args, 9)
            initial = load_checkpoint(root / "actor-9.pt").context_weights
            path = root / "progress-9.pt"
            snapshot = torch.load(path, weights_only=True)
            moment = next(iter(snapshot["policy_opt"]["state"].values()))
            moment["exp_avg"].fill_(1.)
            moment["exp_avg_sq"].fill_(1.)
            torch.save(snapshot, path)
            args.continue_from, args.batch_offset = root, 1
            args.out = root / "rank"
            args.out.mkdir()
            args.response_rank_only, args.train_start = True, 40
            log = pilot.fit(args, 9)
            self.assertEqual(log, pilot.fit(args, 9))
            final = load_checkpoint(args.out / "actor-9.pt").context_weights
            self.assertEqual((initial != final).nonzero().tolist(), [[2, 1]])
            args.response_rank_only = False
            with self.assertRaisesRegex(ValueError, "Resume configuration"):
                pilot.fit(args, 9)

    def test_training_peer_follows_seed_order_and_leaves_arena_history_unchanged(self):
        from benchmarks.training import parameter_pilot as pilot
        from guai_zero.network import PolicyValueNet, save_checkpoint

        with TemporaryDirectory() as tmp:
            history, first, second = [Path(tmp) / name for name in ("history", "first", "second")]
            for path in (history, first, second):
                save_checkpoint(path, PolicyValueNet(8, reveal=False))
            args = Namespace(parent=history, history=history, seeds=[919, 911], training_peers=[first, second])
            players, schedule, config = pilot.training_opponents(args, 911)
            self.assertEqual(schedule, ("parent", "peer", "rule"))
            self.assertEqual(config[1], str(second))
            self.assertIn("peer", players)
            self.assertEqual(args.history, history)
            self.assertNotIn("peer", pilot.opponents(args))
            save_checkpoint(second, PolicyValueNet(8, reveal=True))
            with self.assertRaisesRegex(ValueError, "player observations"):
                pilot.training_opponents(args, 911)

    def test_resume_rejects_changed_peer_weights_and_restoring_history(self):
        import torch
        from benchmarks.training import parameter_pilot as pilot
        from guai_zero.network import PolicyValueNet, save_checkpoint

        with TemporaryDirectory() as tmp, patch.object(pilot, "PAIRS", 2), redirect_stdout(StringIO()):
            folder = Path(tmp)
            base, peer = folder/"base.pt", folder/"peer.pt"
            torch.manual_seed(15)
            for path in (base, peer):
                save_checkpoint(path, PolicyValueNet(8, reveal=False))
            args = Namespace(parent=base, history=base, out=folder, train_start=10, rounds=1,
                             seeds=[9, 10], training_peers=[peer, base])
            log = pilot.fit(args, 9)
            self.assertEqual(log, pilot.fit(args, 9))
            save_checkpoint(peer, PolicyValueNet(8, reveal=False))
            with self.assertRaisesRegex(ValueError, "Resume configuration"):
                pilot.fit(args, 9)
            args.training_peers = None
            with self.assertRaisesRegex(ValueError, "Resume configuration"):
                pilot.fit(args, 9)

    def test_new_round_doubles_budget_and_rejects_reused_deals_or_output(self):
        from benchmarks.training.parameter_pilot import configure_round

        with TemporaryDirectory() as tmp:
            parent = Path(tmp)
            batches = [{"batch": i + 1} for i in range(4)]
            report = dict(training={901: batches, 907: batches}, train_start=500, distinct_deals=True,
                          eval_starts=[800, 1000], prior_deals=[10])
            (parent / "metrics.json").write_text(json.dumps(report))
            args = Namespace(continue_from=parent, out=parent/"next", seeds=[901, 907], train_start=1100)
            configure_round(args, [1700, 1900])
            self.assertEqual((args.batch_offset, args.rounds, args.distinct_deals), (4, 8, True))
            for overlap in (10, 755, 1047, 1611):
                with self.subTest(overlap=overlap), self.assertRaises(ValueError):
                    configure_round(args, [overlap, 1900])
            args.out = parent
            with self.assertRaises(ValueError):
                configure_round(args, [1700, 1900])

    def test_continuation_restores_both_optimizers_and_keeps_new_parent_as_control(self):
        import torch
        from benchmarks.training import parameter_pilot as pilot
        from guai_zero.network import PolicyValueNet, load_checkpoint, save_checkpoint

        with TemporaryDirectory() as tmp, patch.object(pilot, "PAIRS", 2), redirect_stdout(StringIO()):
            folder = Path(tmp)
            base = folder / "base.pt"
            torch.manual_seed(7)
            save_checkpoint(base, PolicyValueNet(8, reveal=False))
            args = Namespace(parent=base, history=base, out=folder, train_start=20,
                             rounds=1, distinct_deals=True)
            pilot.fit(args, 9)
            frozen = load_checkpoint(folder / "actor-9.pt")
            args.continue_from = folder
            args.batch_offset = 1
            args.out = folder / "next"
            args.out.mkdir()
            args.train_start = 30
            pilot.fit(args, 9)
            args.rounds = 2
            log = pilot.fit(args, 9)
            self.assertEqual([r["batch"] for r in log], [2, 3])
            self.assertEqual(log[1]["pairs"][0]["deal"], 34)
            control = load_checkpoint(args.out / "control-9.pt")
            self.assertTrue(torch.equal(frozen.context_weights, control.context_weights))
            state = torch.load(args.out / "progress-9.pt", weights_only=True)
            for opt in ("policy_opt", "value_opt"):
                self.assertEqual({int(x["step"]) for x in state[opt]["state"].values()}, {3})
            args.batch_offset = 0
            with self.assertRaisesRegex(ValueError, "Parent snapshot"):
                pilot.fit(args, 9)

    def test_distinct_deals_reserve_all_256_training_seeds(self):
        from benchmarks.training.parameter_pilot import main

        args = ["pilot", "--parent", "p", "--history", "h", "--out", "unused",
                "--distinct-deals", "--train-start", "100", "--eval-start", "355"]
        with patch("sys.argv", args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)

    def test_paired_gradient_ascends_toward_higher_return_and_cancels_ties(self):
        import torch
        from benchmarks.training.parameter_pilot import SIGMA, loss_gradient

        noise = torch.ones(2, 3, 3)
        noise[1] *= 10
        scores = torch.tensor([[1., -1.], [0.5, 0.5]])
        gradient = loss_gradient(noise, scores)
        torch.testing.assert_close(gradient, torch.full((3, 3), -1 / (2 * SIGMA)))
        torch.testing.assert_close(loss_gradient(-noise, scores.flip(1)), gradient)

    def test_gate_requires_both_blocks_both_seeds_and_combined_intervals(self):
        from benchmarks.training.parameter_pilot import promotion_checks

        def metrics():
            return dict(direct=[1., 0.1, 2.], control_gain=[1., 0.2, 2.], rule_gain=[0., -1., 1.])

        report = dict(first=dict(combined=metrics()), second=dict(combined=metrics()),
                      combined=dict(combined=metrics(), by_seed={1: metrics(), 2: metrics()}))
        self.assertTrue(all(promotion_checks(report).values()))
        for path, value in [(("second", "combined", "direct", 0), 0),
                            (("combined", "by_seed", 1, "control_gain", 0), -0.01),
                            (("combined", "combined", "control_gain", 1), 0),
                            (("combined", "combined", "rule_gain", 2), -0.01)]:
            bad = deepcopy(report)
            row = bad
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = value
            self.assertFalse(all(promotion_checks(bad).values()))

    def test_resume_matches_uninterrupted_and_control_differs_only_in_policy_weights(self):
        import torch
        from benchmarks.training import parameter_pilot as pilot
        from guai_zero.network import PolicyValueNet, load_checkpoint, save_checkpoint

        with TemporaryDirectory() as directory, patch.object(pilot, "PAIRS", 2), redirect_stdout(StringIO()):
            path = Path(directory)
            torch.manual_seed(1)
            parent = path / "parent.pt"
            save_checkpoint(parent, PolicyValueNet(8, reveal=False))
            args = Namespace(parent=parent, history=parent, out=path, train_start=50)
            with patch.object(pilot, "ROUNDS", 1):
                pilot.fit(args, 9)
            with patch.object(pilot, "ROUNDS", 2):
                resumed = pilot.fit(args, 9)
                args.out = path / "full"
                args.out.mkdir()
                self.assertEqual(pilot.fit(args, 9), resumed)
            a = load_checkpoint(path / "actor-9.pt")
            b = load_checkpoint(path / "control-9.pt")
            for name, param in a.state_dict().items():
                if name != "context_weights":
                    self.assertTrue(torch.equal(param, b.state_dict()[name]))
            self.assertFalse(b.context_weights.any())
            args.distinct_deals = True
            with self.assertRaisesRegex(ValueError, "Resume configuration"):
                pilot.fit(args, 9)
            args.distinct_deals = False
            args.train_start += 1
            with self.assertRaisesRegex(ValueError, "Resume configuration"):
                pilot.fit(args, 9)
