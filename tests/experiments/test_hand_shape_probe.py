from importlib.util import find_spec
import unittest

from guai_zero.game import Action, PASS
from guai_zero.game.hand_code import compress_hand
from tests.fixtures import cards


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class HandShapeTests(unittest.TestCase):
    def test_exact_groups_exclude_jokers_and_whole_plays(self):
        from benchmarks.diagnostics.hand_shape_probe import costs

        hand = compress_hand(cards("S3 H3 S4 H4 D4 S5 SJ BJ"))
        self.assertEqual(costs(hand, Action.from_cards(cards("S3 SJ"))),
                         dict(pairs=1, triples=0, singles=2, jokers=1, flushes=0))
        self.assertEqual(costs(hand, Action.from_cards(cards("H4 D4")))["triples"], 1)
        self.assertEqual(costs(hand, Action.from_cards(cards("S4 H4 D4 S3 H3"))),
                         dict(pairs=0, triples=0, singles=1, jokers=0, flushes=0))
        self.assertEqual(costs(hand, PASS)["singles"], 1)

    def test_natural_flushes_account_for_duplicates_overlap_and_complete_plays(self):
        from benchmarks.diagnostics.hand_shape_probe import costs

        hand = compress_hand(cards("S3 S4 S5 S5 S6 S7 S8 BJ"))
        for played, broken in (("S3", 1), ("S4", 2), ("S5", 0), ("S3 S4 S5 S6 S7", 1)):
            with self.subTest(played=played):
                self.assertEqual(costs(hand, Action.from_cards(cards(played)))["flushes"], broken)

    def test_match_requires_same_type_rank_and_physical_jokers(self):
        from benchmarks.diagnostics.matched_singles import alternatives

        hand = compress_hand(cards("S3 H3 S4 H4 D4 S5 S6 BJ SJ"))
        moves = [Action.from_cards(cards(s)) for s in
                 ("S4 H4 D4 S5 BJ", "S4 H4 D4 S3 BJ", "S4 H4 D4 S6 BJ",
                  "S4 H4 D4 S3 SJ", "S3 H3 S4 H4 BJ", "S3 H3 S4 BJ SJ")]
        self.assertEqual(alternatives(hand, moves[0], [*moves, PASS]), [moves[1]])
        self.assertEqual(alternatives(hand, PASS, moves), [])

    def test_margin_sign_and_bootstrap_use_whole_deals(self):
        from benchmarks.diagnostics.hand_shape_probe import compare

        def row(a, b):
            outcomes = {k: dict(head=0, margin=v)
                        for k, v in (("aa", 1), ("ba", 3), ("ab", 1), ("bb", 5))}
            return dict(deal=22, side=0, shape=dict(a=dict(singles=a), b=dict(singles=b)), outcomes=outcomes)
        report = compare([row(1, 2), row(2, 1), row(1, 1)], "singles")
        self.assertEqual((report["n"], report["deals"], report["lower_b"]), (2, 1, 1))
        self.assertEqual(report["margin"], [0., 0., 0.])
        self.assertEqual(compare([row(2, 1)], "singles")["margin"][0], 3.)


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class SingletonPolicyTests(unittest.TestCase):
    def test_pass_bias_preserves_play_scores_and_can_change_pass_choice(self):
        import torch
        from benchmarks.training.singleton_pilot import singleton_logits

        moves = [Action.from_cards(cards("S3")), PASS, Action.from_cards(cards("S4"))]
        logits = torch.tensor([0.1, 0.2, 0.6])
        delta = torch.tensor([1., 0., -1.])
        original = singleton_logits(logits, delta, moves, -0.3)
        for bias in (0., 1., -1.):
            scores = singleton_logits(logits, delta, moves, {"singleton": -0.3, "pass": bias})
            self.assertTrue(torch.equal(scores[[0, 2]], original[[0, 2]]))
            self.assertAlmostEqual(scores[1].item(), original[1].item() + bias)
            self.assertEqual(int(scores.argmax()), 1 if bias == 1. else 2)

    def test_split_keeps_group_maxima_and_changes_only_the_realization_order(self):
        import torch
        from benchmarks.training.singleton_pilot import singleton_logits

        moves = [Action.from_cards(cards(s)) for s in
                 ("S3 H3 D3 C3 S4", "S3 H3 D3 S4 H4", "S3 H3 D3 C3 H5", "S4 H4 D4 C4 S3")]
        moves.append(PASS)
        logits = torch.tensor([1., 0.75, 0.5, 0.625, 0.25])
        delta = torch.tensor([1., 0., -1., 0., 0.])
        # First and third are the same strength. Second has the same key but another type.
        split = singleton_logits(logits, delta, moves, [0., -0.5])
        torch.testing.assert_close(split, torch.tensor([0.5, 0.75, 1., 0.625, 0.25]))
        self.assertEqual(split.argmax().item(), 2)
        reverse = singleton_logits(logits, delta, moves, [-0.5, 0.])
        torch.testing.assert_close(reverse, logits)
        for w in (0., -0.4, 0.1):
            self.assertTrue(torch.equal(singleton_logits(logits, delta, moves, [w, w]),
                                        singleton_logits(logits, delta, moves, w)))

    def test_split_matches_two_stage_greedy_and_allows_pass(self):
        import torch
        from benchmarks.training.singleton_pilot import singleton_logits
        from guai_zero.game.combo_generator import get_legal_actions

        hand = compress_hand(cards("S3 H3 D3 C3 S4 H4 S5 S6 S7 S8 SJ BJ"))
        moves = [m for m in get_legal_actions(hand) if len(m.physical_cards()) == 5] + [PASS]
        generator = torch.Generator().manual_seed(12)
        scores = torch.randn(len(moves), generator=generator)
        delta = torch.randint(-2, 3, (len(moves),), generator=generator).float()
        delta[-1] = 0
        for strength, cards_weight in [(-0.5, 0.2), (0.2, -0.5), (0., 0.6)]:
            groups = [(m.combo_type, m.key_rank_level) for m in moves]
            key = groups[int((scores + strength * delta).argmax())]
            chosen = max((i for i, group in enumerate(groups) if group == key),
                         key=lambda i: scores[i] + cards_weight * delta[i])
            adjusted = singleton_logits(scores, delta, moves, (strength, cards_weight))
            self.assertEqual(int(adjusted.argmax()), chosen)
            self.assertEqual(adjusted[-1], scores[-1])
        scores[-1] = 20
        self.assertEqual(int(singleton_logits(scores, delta, moves, [-0.2, 0.5]).argmax()), len(moves)-1)

    def test_sparse_delta_equals_dense_subtraction_even_for_jokers_and_pass(self):
        from benchmarks.training.singleton_pilot import singleton_delta
        from guai_zero.game.combo_generator import get_legal_actions
        from guai_zero.game.hand_code import rank_counts, subtract

        hand = compress_hand(cards("S3 H3 S4 H4 D4 S5 S6 S7 S8 BJ SJ"))
        def count(h):
            return rank_counts(h)[:-2].count(1)
        for move in [*get_legal_actions(hand), PASS]:
            self.assertEqual(singleton_delta(hand, move), count(subtract(hand, move.cards)) - count(hand))

    def test_weight_only_affects_pre_head_opponent_responses(self):
        from dataclasses import replace
        import numpy as np
        import torch
        from benchmarks.training.singleton_pilot import SingletonPolicy
        from guai_zero.game import GamePlay
        from guai_zero.network import NetEvaluator, PolicyValueNet

        torch.manual_seed(9)
        net = PolicyValueNet(8, reveal=False)
        base = NetEvaluator(net)
        env = GamePlay()
        env.cur_state = env.engine.from_hands([cards(h) for h in
            ("H4 S5 C5", "S6", "S7", "S8", "S9", "S10")], last_player=5,
            last_action=Action.from_cards(cards("S3")))
        obs, moves = env.observe(), env.get_legal_actions()
        policy = SingletonPolicy(net)
        np.testing.assert_array_equal(policy(obs, moves)[0], base(obs, moves)[0])
        policy.weight = -0.5
        for other in (replace(obs, last_non_pass_player=2), replace(obs, last_non_pass_player=-1),
                      replace(obs, finish_order=(3,))):
            np.testing.assert_array_equal(policy(other, moves)[0], base(other, moves)[0])
        scores, value = policy(obs, moves)
        original, old_value = base(obs, moves)
        self.assertEqual(value, old_value)
        self.assertTrue((scores > 0).all())
        self.assertGreater(scores[moves.index(Action.from_cards(cards("H4")))],
                           original[moves.index(Action.from_cards(cards("H4")))])
        with self.assertRaises(ValueError):
            SingletonPolicy(PolicyValueNet(8, reveal=True))
        policy.weight = {"singleton": 0., "pass": 1.}
        self.assertGreater(policy(obs, moves)[0][moves.index(PASS)], original[moves.index(PASS)])
        for other in (replace(obs, last_non_pass_player=2), replace(obs, last_non_pass_player=-1),
                      replace(obs, finish_order=(3,))):
            np.testing.assert_array_equal(policy(other, moves)[0], base(other, moves)[0])


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class SingletonResumeTests(unittest.TestCase):
    def test_pass_bias_has_its_own_adam_clock_and_resumes_both_parameters(self):
        import torch
        from benchmarks.training.singleton_pilot import STEP, restore_updates

        params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(2)]
        opt = torch.optim.Adam(params, lr=STEP)
        logs = []
        for i in range(6):
            params[0].grad = torch.tensor([i - 2.5])
            if i >= 4:
                params[1].grad = torch.tensor([0.5-i])
            opt.step()
            def pack(values):
                return values[0] if i < 4 else {"singleton": values[0], "pass": values[1]}
            logs.append(dict(gradient=pack([p.grad.item() for p in params if p.grad is not None]),
                             weight=pack([p.item() for p in params])))
        w, bias = (torch.nn.Parameter(torch.zeros(1)) for _ in range(2))
        resumed = torch.optim.Adam([w, bias], lr=STEP)
        restore_updates(w, resumed, logs[:4], bias)
        self.assertNotIn(bias, resumed.state)
        restore_updates(w, resumed, logs[4:], bias)
        for actual, expected in zip((w, bias), params):
            self.assertTrue(torch.equal(actual, expected))
            for key in ("step", "exp_avg", "exp_avg_sq"):
                self.assertTrue(torch.equal(resumed.state[actual][key], opt.state[expected][key]))

    def test_rebuilt_adam_matches_uninterrupted_steps_and_checks_recorded_weights(self):
        import torch
        from benchmarks.training.singleton_pilot import STEP, restore_updates

        original = torch.nn.Parameter(torch.zeros(2))
        optimizer = torch.optim.Adam([original], lr=STEP)
        updates = []
        for gradient in ([0.4, -0.5], [0.1, 0.8], [-0.1, 0.3]):
            original.grad = torch.tensor(gradient)
            optimizer.step()
            updates.append(dict(weight=original.tolist(), gradient=gradient))
        restored = torch.nn.Parameter(torch.zeros(2))
        second = torch.optim.Adam([restored], lr=STEP)
        restore_updates(restored, second, updates[:2])
        restore_updates(restored, second, updates[2:])
        self.assertTrue(torch.equal(original, restored))
        for key in ("step", "exp_avg", "exp_avg_sq"):
            self.assertTrue(torch.equal(optimizer.state[original][key], second.state[restored][key]))
        with self.assertRaisesRegex(ValueError, "gradient"):
            restore_updates(restored, second, [dict(weight=[9., 9.], gradient=[0., 0.])])

    def test_continuation_uses_frozen_parent_and_rejects_overlapping_deals(self):
        from argparse import Namespace
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json
        from benchmarks.training import singleton_pilot as p

        with TemporaryDirectory() as folder:
            root = Path(folder)
            args = Namespace(continue_from=root, out=root/"next", seeds=[3, 5], history=root/"history",
                             train_start=600, split_singletons=False)
            logs = [dict(batch=i+1, gradient=0., weight=0.) for i in range(4)]
            meta = dict(parent=str(root/"frozen"), history=str(args.history), weights={3: 0., 5: 0.},
                        sigma=p.SIGMA, step=p.STEP, training={3: logs, 5: logs}, train_start=10,
                        eval_starts=[300, 500], prior_deals=[1])
            (root/"metrics.json").write_text(json.dumps(meta))
            p.configure_round(args, [1200, 1400])
            self.assertEqual((args.parent, args.rounds, len(args.updates[3])), (root/"frozen", 8, 4))
            for start in (1, 10, 301, 545, 1111):
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    p.configure_round(args, [start, 1400])
            args.split_singletons = True
            with self.assertRaisesRegex(ValueError, "configuration"):
                p.configure_round(args, [1200, 1400])

    def test_resume_uses_same_perturbations_and_refuses_changed_mode(self):
        from argparse import Namespace
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import torch
        from benchmarks.training import singleton_pilot as p
        from guai_zero.network import PolicyValueNet, save_checkpoint

        with TemporaryDirectory() as folder, patch.object(p, "PAIRS", 2), patch.object(p.arena, "GAMES", 4):
            root = Path(folder)
            torch.manual_seed(8)
            save_checkpoint(root/"actor-3.pt", PolicyValueNet(8, reveal=False))
            args = Namespace(parent=root, history=root/"actor-3.pt", out=root, updates={3: []},
                             initial={3: 0.}, split_singletons=True, rounds=1, train_start=900)
            first = p.fit(args, 3)
            args.rounds = 2
            resumed = p.fit(args, 3)
            self.assertEqual(resumed[:1], first)
            args.out = root/"fresh"
            args.out.mkdir()
            self.assertEqual(p.fit(args, 3), resumed)
            args.split_singletons = False
            with self.assertRaisesRegex(ValueError, "resume configuration"):
                p.fit(args, 3)

    def test_learn_pass_continues_scalar_parent_and_blocks_silent_mode_change(self):
        from argparse import Namespace
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import json
        import torch
        from benchmarks.training import singleton_pilot as p
        from guai_zero.network import PolicyValueNet, save_checkpoint

        with TemporaryDirectory() as folder, patch.object(p, "PAIRS", 2), patch.object(p.arena, "GAMES", 4):
            root = Path(folder)
            torch.manual_seed(19)
            path = root / "actor-3.pt"
            save_checkpoint(path, PolicyValueNet(8, reveal=False))
            args = Namespace(parent=root, history=path, out=root, seeds=[3], continue_from=None,
                             train_start=10, split_singletons=False, learn_pass=False)
            p.configure_round(args, [100, 300])
            args.rounds = 1
            first = p.fit(args, 3)
            report = dict(parent=str(root), history=str(path), sigma=p.SIGMA, step=p.STEP,
                          train_start=10, eval_starts=[100, 300], training={3: first},
                          weights={3: first[-1]["weight"]})
            (root / "metrics.json").write_text(json.dumps(report))
            args.learn_pass = True
            args.continue_from, args.out, args.train_start = root, root / "next", 500
            args.out.mkdir()
            p.configure_round(args, [600, 800])
            self.assertEqual(args.initial[3], first[-1]["weight"])
            logs = p.fit(args, 3)
            self.assertEqual(logs, p.fit(args, 3))
            self.assertEqual(set(logs[-1]["weight"]), {"singleton", "pass"})
            self.assertEqual([b["batch"] for b in logs], [2, 3])
            report.update(learn_pass=True, prior_updates=args.updates, training={3: logs},
                          weights={3: logs[-1]["weight"]}, train_start=500, eval_starts=[600, 800])
            (args.out / "metrics.json").write_text(json.dumps(report))
            args.continue_from, args.out, args.train_start = args.out, root / "third", 1000
            p.configure_round(args, [1100, 1300])
            self.assertEqual(args.initial[3], logs[-1]["weight"])
            args.learn_pass = False
            with self.assertRaisesRegex(ValueError, "configuration"):
                p.configure_round(args, [1100, 1300])
