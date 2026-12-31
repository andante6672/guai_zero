from collections import Counter
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class H1PoolTests(unittest.TestCase):
    def test_quarter_replacement_preserves_control_and_balances_sides(self):
        from benchmarks.training.singleton_pilot import PAIRS, training_opponent

        old = [training_opponent(i, False) for i in range(PAIRS)]
        new = [training_opponent(i, True) for i in range(PAIRS)]
        self.assertEqual(old, [("parent", "history", "rule")[i // 2 % 3] for i in range(32)])
        self.assertEqual(sum(a != b for a, b in zip(old, new)), 8)
        for side in (0, 1):
            self.assertEqual(Counter(new[side::2]), dict(parent=4, history=4, rule=4, h1=4))

    def test_fixed_opponent_gain_is_distinct_from_parent_and_direct_comparisons(self):
        from benchmarks.arena.h1_pool import summarize

        def pair(x):
            return [dict(margin=x), dict(margin=0)]

        def games(x):
            return {"mixed/parent": pair(2), "mixed/control": pair(-2),
                    "mixed/rule": pair(x), "mixed/history": pair(4),
                    "control/rule": pair(1), "control/history": pair(2),
                    "parent/rule": pair(3), "parent/history": pair(6)}

        row = dict(results={"a": games(3), "b": games(5)})
        report = summarize([row], ["a", "b"])
        combined = report["combined"]
        self.assertEqual(combined["direct"], [1.] * 3)
        self.assertEqual(combined["mixed/control"], [-1.] * 3)
        self.assertEqual(combined["control_gain"], [1.25] * 3)
        self.assertEqual(combined["rule_gain"], [.5] * 3)
        self.assertEqual(combined["parent_gain"], [-.25] * 3)
        self.assertEqual(report["by_seed"]["a"]["control_gain"][0], 1.)

    def test_holdout_is_separate_and_paired_by_deal(self):
        from benchmarks.arena.h1_pool import summarize

        def row(margin):
            return dict(results={"a": {k: [dict(margin=v)] * 2 for k, v in
                                       (("mixed/h2", margin), ("control/h2", margin-1), ("parent/h2", 5))}})

        metrics = summarize([row(3), row(-2)], ["a"])["combined"]
        self.assertEqual(metrics["gain/h2"], [1.] * 3)
        self.assertNotIn("control_gain", metrics)

    def test_pairing_uses_distinct_groups_and_rejects_reused_validation_deals(self):
        import json
        from argparse import Namespace
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from benchmarks.training.h1_pool import prepare

        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = Namespace(singleton=root, train_start=3000, eval_start=5000, out=root/"new")
            for group, seeds, start in (("main", [1, 2], 0), ("confirm", [3, 4], 1000)):
                parent = root / f"single-{group}"
                parent.mkdir()
                batches = [dict(batch=i, gradient=0., weight=0.) for i in range(1, 5)]
                report = dict(weights={s: 0. for s in seeds}, training={s: batches for s in seeds},
                              parent="base", history="history.pt", sigma=.30, step=.12,
                              train_start=start, eval_starts=[start+300, start+500])
                (parent/"metrics.json").write_text(json.dumps(report))
            runs, starts = prepare(args)
            self.assertEqual([r.train_start for r in runs], [3000, 3000, 3512, 3512])
            self.assertEqual([r.h1_pool for r in runs], [False, True, False, True])
            self.assertEqual(len(starts), 4)
            self.assertEqual(runs[0].updates, runs[1].updates)
            args.reset_adam = True
            runs, _ = prepare(args)
            self.assertFalse(any(r.h1_pool for r in runs))
            self.assertEqual([r.reset_adam for r in runs], [False, True, False, True])
            self.assertEqual(runs[0].updates, runs[1].updates)
            args.reset_adam, args.residual = False, True
            runs, _ = prepare(args)
            self.assertEqual([r.residual for r in runs], [False, True, False, True])
            self.assertFalse(any(r.h1_pool or r.reset_adam for r in runs))
            args.residual, args.same_deal = False, True
            runs, _ = prepare(args)
            self.assertTrue(all(r.residual and not r.h1_pool and not r.reset_adam for r in runs))
            self.assertEqual([r.same_deal for r in runs], [False, True, False, True])
            for overlap in (300, 3500, 4000):
                args.eval_start = overlap
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    prepare(args)

    def test_same_deal_changes_only_negative_deals_and_guards_resume(self):
        from argparse import Namespace
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from benchmarks.training import singleton_pilot as pilot
        from guai_zero.network import PolicyValueNet, save_checkpoint

        def play(env, actor, other, side, deal):
            calls.append((deal, side, actor.residual.tolist()))
            return 0., []

        with TemporaryDirectory() as folder, patch.object(pilot, "play", play):
            root = Path(folder)
            save_checkpoint(root/"actor-3.pt", PolicyValueNet(8, reveal=False))
            args = Namespace(parent=root, history=root/"actor-3.pt", out=root,
                             initial={3: 0.}, updates={3: []}, rounds=2, train_start=800, residual=True)
            calls = []
            control = pilot.fit(args, 3)
            original, calls = calls, []
            args.same_deal = True
            with self.assertRaisesRegex(ValueError, "resume configuration"):
                pilot.fit(args, 3)
            args.out = root/"paired"
            args.out.mkdir()
            paired = pilot.fit(args, 3)
            self.assertEqual(len(calls), 128)
            for i, (deal, side, perturbation) in enumerate(calls):
                self.assertEqual(deal, 800 + i // 64 * 64 + i % 64 // 2)
                self.assertEqual(original[i], (deal + i % 2 * 32, side, perturbation))
            for a, b in zip(control, paired):
                self.assertEqual([g["opponent"] for g in a["games"]], [g["opponent"] for g in b["games"]])
            self.assertEqual(pilot.fit(args, 3), paired)

    def test_reset_keeps_policy_and_restarts_adam_once_even_after_resume(self):
        from argparse import Namespace
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import torch
        from benchmarks.training import singleton_pilot as pilot
        from guai_zero.network import PolicyValueNet, save_checkpoint

        def play(env, actor, other, side, deal):
            return (1. if deal % 4 < 2 else -1.), []

        with TemporaryDirectory() as folder, patch.object(pilot, "PAIRS", 2), \
                patch.object(pilot.arena, "GAMES", 4), patch.object(pilot, "play", play):
            root = Path(folder)
            save_checkpoint(root/"actor-3.pt", PolicyValueNet(8, reveal=False))
            w = torch.nn.Parameter(torch.zeros(1))
            opt = torch.optim.Adam([w], lr=pilot.STEP)
            w.grad = torch.ones_like(w)
            opt.step()
            prior = [dict(gradient=1., weight=w.item())]
            args = Namespace(parent=root, history=root/"actor-3.pt", out=root,
                             initial={3: w.item()}, updates={3: prior}, rounds=1, train_start=800,
                             reset_adam=True)
            first = pilot.fit(args, 3)
            args.rounds = 3
            resumed = pilot.fit(args, 3)
            self.assertEqual(first, resumed[:1])
            self.assertEqual([r["batch"] for r in resumed], [2, 3, 4])
            self.assertEqual([r.get("reset_adam", False) for r in resumed], [True, False, False])
            fresh = torch.optim.Adam([w], lr=pilot.STEP)
            for row in resumed:
                w.grad = torch.tensor([row["gradient"]])
                fresh.step()
                self.assertEqual(w.item(), row["weight"])
            args.reset_adam = False
            with self.assertRaisesRegex(ValueError, "resume configuration"):
                pilot.fit(args, 3)
            args.out = root/"control"
            args.out.mkdir()
            control = pilot.fit(args, 3)
            self.assertEqual(control[0]["games"], first[0]["games"])
            self.assertNotEqual(control[0]["weight"], first[0]["weight"])

    def test_reset_scores_compare_to_restored_adam(self):
        from benchmarks.arena.h1_pool import summarize

        matches = {f"{mode}/h2": [dict(margin=value)] * 2
                   for mode, value in (("parent", 5), ("control", -1), ("reset", 1))}
        result = summarize([dict(results={"s": matches})], ["s"], "reset")
        self.assertEqual(result["combined"]["gain/h2"], [2.] * 3)

    def test_zero_readout_reproduces_parent_and_saved_weights_reload(self):
        import numpy as np
        import torch
        from benchmarks.training.singleton_pilot import SingletonPolicy
        from guai_zero.game import GamePlay
        from guai_zero.network import PolicyValueNet

        torch.manual_seed(67)
        model = PolicyValueNet(16, reveal=False)
        parent = SingletonPolicy(model, -.4)
        zero = SingletonPolicy(model, -.4, residual=torch.zeros(16))
        env = GamePlay()
        state = env.reset(17)
        for _ in range(12):
            obs, moves = env.observe(), env.get_legal_actions()
            expected, v = parent(obs, moves)
            actual, new_v = zero(obs, moves)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(v, new_v)
            state = env.step(moves[expected.argmax()])
            if state.terminal:
                break
        env.reset(17)
        obs, moves = env.observe(), env.get_legal_actions()
        weights = torch.randn(16)
        actor = SingletonPolicy(model, -.4, residual=weights)
        loaded = SingletonPolicy(model, dict(singleton=-.4, residual=weights.tolist()))
        np.testing.assert_array_equal(actor(obs, moves)[0], loaded(obs, moves)[0])
        self.assertFalse(np.array_equal(actor(obs, moves)[0], parent(obs, moves)[0]))
        with self.assertRaises(ValueError):
            SingletonPolicy(model, -.4, residual=[0.])
