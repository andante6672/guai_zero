from argparse import Namespace
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from guai_zero.game import Action, GamePlay, PASS
from tests.fixtures import cards


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class RankSumTests(unittest.TestCase):
    def test_split_cost_counts_each_partly_used_rank_once(self):
        from benchmarks.training.singleton_pilot import split_count
        from guai_zero.game.hand_code import compress_hand

        hand = compress_hand(cards("S3 H3 D3 S4 H4 SJ SJ BJ"))
        for played, count in [("S3 H3", 1), ("S3 H3 D3", 0), ("S4 H4", 0), ("SJ", 1), ("BJ", 0)]:
            self.assertEqual(split_count(hand, Action.from_cards(cards(played))), count)
        self.assertEqual(split_count(hand, PASS), 0)

    def test_split_cost_starts_at_parent_and_leaves_teammate_unchanged(self):
        import numpy as np
        from benchmarks.training.singleton_pilot import SingletonPolicy, split_count
        from guai_zero.network import PolicyValueNet

        model = PolicyValueNet(8, reveal=False)
        weights = dict(singleton=-.4, rank_sum=.45)
        parent = SingletonPolicy(model, weights)
        actor = SingletonPolicy(model, dict(weights, split_cost=0.))
        env = GamePlay()
        env.cur_state = env.engine.from_hands([cards(h) for h in
            ("H4 S5 C5", "S6", "S7", "S8", "S9", "S10")], last_player=5,
            last_action=Action.from_cards(cards("S3")))
        obs, moves = env.observe(), env.get_legal_actions()
        base, value = parent(obs, moves)
        np.testing.assert_array_equal(actor(obs, moves)[0], base)
        actor.split_cost = .6
        expected = base * np.exp([-.6 * split_count(obs.hand, m) for m in moves])
        actual, v = actor(obs, moves)
        np.testing.assert_allclose(actual, expected / expected.sum(), atol=1e-6)
        self.assertEqual(value, v)
        teammate = replace(obs, last_non_pass_player=2)
        np.testing.assert_array_equal(actor(teammate, moves)[0], parent(teammate, moves)[0])

    def test_rank_sum_counts_physical_copies_and_jokers(self):
        from benchmarks.training.singleton_pilot import rank_sum

        self.assertEqual(rank_sum(PASS), 0)
        for hand, score in [("S3 H3", 2.4), ("H2", 0), ("SJ", -.1), ("BJ", -.2)]:
            self.assertEqual(rank_sum(Action.from_cards(cards(hand))), score)

    def test_zero_matches_parent_and_teammate_is_unchanged(self):
        import numpy as np
        from benchmarks.training.singleton_pilot import SingletonPolicy, rank_sum
        from guai_zero.network import PolicyValueNet

        model = PolicyValueNet(8, reveal=False)
        parent = SingletonPolicy(model, -.4)
        zero = SingletonPolicy(model, dict(singleton=-.4, rank_sum=0.))
        actor = SingletonPolicy(model, dict(singleton=-.4, rank_sum=.5))
        env = GamePlay()
        env.cur_state = env.engine.from_hands([cards(h) for h in
            ("H4 S5 C5", "S6", "S7", "S8", "S9", "S10")], last_player=5,
            last_action=Action.from_cards(cards("S3")))
        obs, moves = env.observe(), env.get_legal_actions()
        for view in (obs, replace(obs, finish_order=(3,)), replace(obs, last_non_pass_player=-1)):
            base, value = parent(view, moves)
            np.testing.assert_array_equal(zero(view, moves)[0], base)
            expected = base * np.exp([.5 * rank_sum(m) for m in moves])
            probs, new_value = actor(view, moves)
            np.testing.assert_allclose(probs, expected / expected.sum(), atol=1e-6)
            self.assertEqual(value, new_value)
        teammate = replace(obs, last_non_pass_player=2)
        np.testing.assert_array_equal(actor(teammate, moves)[0], parent(teammate, moves)[0])
        hands = env.cur_state.hands
        env.cur_state = replace(env.cur_state, hands=(hands[0], *reversed(hands[1:])))
        np.testing.assert_array_equal(actor(obs, moves)[0], actor(env.observe(), moves)[0])

    def test_new_optimizer_then_double_budget_with_recorded_gradients(self):
        from benchmarks.training.singleton_pilot import configure_round, SIGMA, STEP

        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = Namespace(continue_from=root, out=root/"next", history=Path("history"), seeds=[1, 2],
                             train_start=1200, rank_sum=True, split_singletons=False, learn_pass=False)
            logs = [dict(batch=i, gradient=0., weight=0.) for i in range(1, 5)]
            report = dict(weights={s: 0. for s in args.seeds}, training={s: logs for s in args.seeds},
                          parent="base", history="history", sigma=SIGMA, step=STEP,
                          train_start=0, eval_starts=[300, 500])
            path = root/"metrics.json"
            path.write_text(json.dumps(report))
            configure_round(args, (2000, 2200))
            self.assertEqual(args.initial[1], dict(singleton=0., rank_sum=0.))
            self.assertEqual((args.rounds, args.updates[1]), (4, []))
            report.update(rank_sum=True, weights={s: dict(singleton=-.4, rank_sum=0.) for s in args.seeds})
            path.write_text(json.dumps(report))
            configure_round(args, (2000, 2200))
            self.assertEqual(args.initial[1]["singleton"], -.4)
            self.assertEqual((args.rounds, len(args.updates[1])), (8, 4))
            with self.assertRaisesRegex(ValueError, "disjoint"):
                configure_round(args, (300, 2200))
            args.split_cost = True
            configure_round(args, (2000, 2200))
            self.assertEqual((args.frozen_batches, args.rounds, args.updates[1]), (4, 8, []))
            self.assertEqual(args.initial[1], dict(singleton=-.4, rank_sum=0., split_cost=0.))
            batches = [dict(batch=i, gradient=0., weight=0.) for i in range(5, 13)]
            report.update(split_cost=True, frozen_batches=4, weights=args.initial,
                          training={s: batches for s in args.seeds})
            path.write_text(json.dumps(report))
            args.train_start = 3000
            configure_round(args, (2000, 2200))
            self.assertEqual((args.frozen_batches, args.rounds, len(args.updates[1])), (4, 16, 8))
            args.split_cost = False
            with self.assertRaisesRegex(ValueError, "Split cost"):
                configure_round(args, (2000, 2200))

    def test_holdout_pairs_final_weights_and_reserves_all_seen_deals(self):
        from benchmarks.arena.rank_holdout import load_round
        from benchmarks.training.singleton_pilot import configure_round, SIGMA, STEP

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for group, seeds, start in (("main", [1, 2], 0), ("confirm", [3, 4], 1000)):
                path = root/f"single-{group}"
                path.mkdir()
                report = dict(rank_sum=True, parent="base", history="history", sigma=SIGMA, step=STEP,
                              initial={s: dict(singleton=-.4, rank_sum=.3) for s in seeds},
                              weights={s: dict(singleton=-.4, rank_sum=.6) for s in seeds},
                              training={s: [dict(batch=1, weight=.6, gradient=.1)] for s in seeds},
                              prior_deals=[900], train_start=start, eval_starts=[start+300, start+500])
                (path/"metrics.json").write_text(json.dumps(report))
            models, groups, _ = load_round(root, (2000, 2200))
            self.assertEqual(groups["confirm"], ["3", "4"])
            self.assertEqual(models["3"][1]["control"]["rank_sum"], .3)
            self.assertEqual(models["3"][1]["actor"]["rank_sum"], .6)
            for reused in (0, 900, 1000, 1500, 2201):
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    load_round(root, (reused, 2200))
            (root/"holdout").mkdir()
            (root/"holdout/metrics.json").write_text(json.dumps(dict(starts=[2000, 2200])))
            args = Namespace(continue_from=path, out=root/"next", history=Path("history"), seeds=seeds,
                             train_start=3000, rank_sum=True, split_singletons=False, learn_pass=False)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                configure_round(args, (2247, 2600))
            (root/"recheck").mkdir()
            (root/"recheck/starts.json").write_text(json.dumps([2300, 2400, 2500, 2600]))
            with self.assertRaisesRegex(ValueError, "disjoint"):
                configure_round(args, (2347, 2800))
