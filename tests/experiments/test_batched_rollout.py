from collections import deque
from importlib.util import find_spec
from queue import Queue
from threading import Event
from time import perf_counter
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class BatchedTests(unittest.TestCase):
    def test_all_legal_actions_keep_the_original_order(self):
        from guai_zero.game import GamePlay
        from guai_zero.game.rule import SIMPLE_TYPES, FIVE_TYPES
        from guai_zero.game.combo_generator import get_legal_actions
        from benchmarks.training.batched_rollout import cached_moves

        hands = list(GamePlay().reset(120000).hands)
        hands.extend([bytes(13) + bytes([3, 3]), bytes([0x55, 0x11]) + bytes(11) + bytes([2, 1])])
        for hand in hands:
            for target in (*SIMPLE_TYPES.values(), *FIVE_TYPES, None):
                for level in (-1, 4, 12, 13, 14) if target in SIMPLE_TYPES.values() else (3,):
                    self.assertEqual(cached_moves(hand, target, level), get_legal_actions(hand, target, level))

    def test_frozen_scores_match_lead_and_both_response_contexts(self):
        import torch
        from benchmarks.training.batched_rollout import frozen_scores
        from guai_zero.encoder.features import STATE_DIM, ACTION_DIM, CURRENT_SEATS, LAST_SEATS
        from guai_zero.network import PolicyValueNet

        torch.manual_seed(901)
        x, a = torch.rand(3, STATE_DIM), torch.rand(9, ACTION_DIM)
        x[:, CURRENT_SEATS] = 0
        x[:, LAST_SEATS] = 0
        x[:, CURRENT_SEATS.start] = 1
        x[1, LAST_SEATS.start+2] = 1
        x[2, LAST_SEATS.start+1] = 1
        owner = torch.tensor([0,0,1,1,1,2,2,2,2])
        net = PolicyValueNet(8, reveal=False)
        for use_context in (False, True):
            if use_context:
                net.enable_context_weights()
                with torch.no_grad():
                    net.context_weights.normal_()
            expected = torch.cat([net(x[i:i+1], a[owner==i][None])[0][0] for i in range(3)])
            torch.testing.assert_close(frozen_scores(net, x, a, owner), expected)
        net.enable_pass_head()
        with self.assertRaises(ValueError):
            frozen_scores(net, x, a, owner)

    def test_inference_batch_limits_and_end_signals(self):
        from benchmarks.training.batched_rollout import next_batch

        requests, pending, done = Queue(), deque(), set()
        def get(limit=4):
            return next_batch(requests, pending, limit, 6, 0, 4, done)
        for n in [3, 3, 4, 1]:
            requests.put((('v',), n, 'actor', perf_counter()))
        self.assertEqual([item[1] for item in get()], [3,3])
        self.assertEqual([item[1] for item in get(1)], [4])
        requests.put((None, 0, 0, 0))
        self.assertEqual([item[1] for item in get()], [1])
        self.assertEqual(done, {0})

    def test_fused_encoder_and_packed_residual_agree_with_reference(self):
        import numpy as np
        import torch
        from benchmarks.training import batched_rollout as trial
        from benchmarks.training.singleton_pilot import SingletonPolicy
        from guai_zero.network import PolicyValueNet
        from guai_zero.game import GamePlay

        torch.manual_seed(907)
        parent = SingletonPolicy(PolicyValueNet(8, reveal=False),
                                 dict(singleton=-.4, rank_sum=.45, split_cost=.6))
        net = trial.base.Residual(32)
        with torch.no_grad():
            net.state[-1].weight.normal_(std=.01)
        game = GamePlay()
        game.reset(120012)
        obs, moves = game.observe(), game.get_legal_actions()[:17]
        expected = trial.base.Player(parent, net).scores(obs,moves)
        with patch.object(trial.base, 'action_features', side_effect=AssertionError("duplicate encoding")):
            fused = trial.EncodedPlayer(parent, net).scores(obs,moves)
        for a,b in zip(expected,fused):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
        _, _, x, actions, _ = fused
        size = len(moves)
        result = torch.zeros(2,2,size)
        buffers = (None, x.repeat(2,1), actions.repeat(2,1,1), result)
        trial.infer(net,dict(parent=parent.base.model),buffers,
                    [((1,0,0),size,'actor',0), ((1,1,1),2,'actor',0)],'cpu')
        base = parent.adjust_scores(obs,moves,result[0,0])[0]
        torch.testing.assert_close(base+result[0,1],expected[0])
        torch.testing.assert_close(result[1,1,:2],net(x,actions[:2]))
        self.assertTrue(np.isfinite(result.numpy()).all())

    def test_shared_trace_copied_before_next_seed_overwrites_it(self):
        import numpy as np
        import torch
        from benchmarks.training import batched_rollout as trial

        runner = trial.Backend()
        runner.shared = Mock()
        runner.buffers = [torch.ones(1,2,3)]
        pool = Mock()
        pool.map.return_value = [(1.,(None,2,None,None))]
        games,_ = runner.collect(pool,Mock(),[None])
        runner.buffers[0].zero_()
        np.testing.assert_array_equal(games[0][1][1],np.ones((2,3)))

    def test_oversized_trace_uses_the_original_complete_array(self):
        import numpy as np
        from benchmarks.training import batched_rollout as trial

        actions = np.zeros((trial.CAPACITY + 1, trial.base.ACTION_DIM), dtype=np.float32)
        game = (1., (None, actions, None, None))
        self.assertIs(trial.store_trace(0, game), game)
        runner = trial.Backend()
        runner.shared = Mock()
        pool = Mock()
        pool.map.return_value = [game]
        games, stats = runner.collect(pool, Mock(), [None])
        self.assertIs(games[0][1][1], actions)
        self.assertEqual(stats["oversize_traces"], 1)

    def test_bad_worker_messages_abort_before_any_update(self):
        from benchmarks.training.batched_rollout import Backend

        result = (0, (1., None), 0)
        for error, rows in [("Stale", []), ("Duplicate", [result, result]), ("Missing", [])]:
            with self.subTest(error):
                runner = Backend(mode="residual", contexts=1)
                runner.workers = 1
                requests, stop = Queue(), Event()
                runner.bus = requests, [Queue()], Mock(), stop
                pool = Mock()
                pool.submit.return_value.result.return_value = rows
                if error == "Stale":
                    requests.put(((0, 0, 0, 0, 1), 2, "actor", perf_counter()))
                else:
                    requests.put((None, 0, 0, 0.))
                with self.assertRaisesRegex(RuntimeError, error):
                    runner.batched(pool, Mock(), [None])
                self.assertTrue(stop.is_set())

    def test_matrix_screens_topology_then_packages_sweep(self):
        from argparse import Namespace
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from zipfile import ZipFile
        from benchmarks.training import throughput

        calls = []
        def trial(args, out, breakdown):
            calls.append((args.workers, args.affinity, args.rounds, args.sweep))
            (out / "benchmark.json").write_text("{}")
            rate = args.workers + (args.affinity == "auto")
            return {"baseline": dict(matched=128, total=128, games_s=rate),
                    "diverged": dict(matched=127, total=128, games_s=100-rate)}

        topology = dict(logical=24, p=[0,1], e=[2])
        args = Namespace(width=1024, workers=14, rounds=3)
        with TemporaryDirectory() as folder, patch.object(throughput, "benchmark", trial), \
                patch.object(throughput.base, "topology", return_value=([], topology)), \
                patch.object(throughput, "profile", return_value={}):
            throughput.matrix(args, Path(folder))
            with ZipFile(Path(folder) / "results.zip") as archive:
                self.assertIn("sweep/benchmark.json", archive.namelist())
                self.assertIn("matrix.json", archive.namelist())
        self.assertEqual(calls, [(6, "os", 1, False), (10, "os", 1, False),
                                 (14, "os", 1, False), (14, "auto", 1, False),
                                 (14, "auto", 3, True)])
