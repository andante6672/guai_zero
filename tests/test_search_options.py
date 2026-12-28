from argparse import ArgumentParser
from contextlib import contextmanager, redirect_stderr
from io import StringIO
import unittest
from unittest.mock import Mock, patch

from guai_zero.game import GameEngine
from guai_zero.mcts import RolloutEvaluator, search_options, uniform_evaluator


class SearchOptionTests(unittest.TestCase):
    def setUp(self):
        self.parser = ArgumentParser()
        search_options.add_hybrid_options(self.parser)

    def test_default_search_does_not_inspect_or_bind_cpus(self):
        args = self.parser.parse_args([])
        with patch.object(search_options, "available_cpus") as available:
            with search_options.search_evaluator(self.parser, args, GameEngine()) as evaluator:
                self.assertIs(evaluator, uniform_evaluator)
        available.assert_not_called()

    def test_hybrid_flags_validate_manual_pools(self):
        cases = (
            ("--rollout-workers", "4"),
            ("--hybrid", "--p-cpus", "0-3"),
            ("--hybrid", "--p-cpus", "0-3", "--e-cpus", "2-6"),
            ("--hybrid", "--rollouts-per-leaf", "0"),
            ("--hybrid", "--rollout-weight", "0.5"),
        )
        for arguments in cases:
            with self.subTest(arguments=arguments), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                search_options.validate_hybrid_options(self.parser, self.parser.parse_args(arguments), network=False)

    def test_detection_failure_falls_back_to_the_requested_normal_evaluator(self):
        args = self.parser.parse_args(["--hybrid"])
        output = StringIO()
        with (patch.object(search_options, "available_cpus", side_effect=OSError("unsupported")),
              redirect_stderr(output)):
            with search_options.search_evaluator(self.parser, args, GameEngine(), serial_rollout=True) as evaluator:
                self.assertIsInstance(evaluator, RolloutEvaluator)
        self.assertIn("Using the standard evaluator", output.getvalue())

    def test_manual_cpu_list_cannot_escape_the_process_mask(self):
        args = self.parser.parse_args(["--hybrid", "--p-cpus", "0", "--e-cpus", "1-2"])
        output = StringIO()
        with (patch.object(search_options, "available_cpus", return_value=frozenset({0, 1})),
              redirect_stderr(output), self.assertRaises(SystemExit)):
            with search_options.search_evaluator(self.parser, args, GameEngine()):
                self.fail("Unavailable CPU must be rejected")
        self.assertIn("Selected logical CPUs are unavailable: [2]", output.getvalue())

    def test_worker_cap_matches_available_e_cpus_and_loads_network_inside_p_scope(self):
        args = self.parser.parse_args(["--hybrid", "--rollout-workers", "16", "--rollouts-per-leaf", "6"])
        engine = GameEngine()
        events = []
        model = Mock()

        @contextmanager
        def tree_pool(cpus):
            self.assertEqual(cpus, {0, 1})
            events.append("pin P")
            yield
            events.append("restore P")

        @contextmanager
        def rollout_pool(engine, cpus, base, *, workers, samples, weight, seed):
            self.assertEqual(cpus, {2, 3, 4})
            self.assertEqual((workers, samples, weight), (3, 6, 0.5))
            events.append("start E")
            yield base
            events.append("stop E")

        def load_model():
            events.append("load model")
            return model

        with (patch.object(search_options, "_cpu_pools", return_value=(frozenset({0, 1}), frozenset({2, 3, 4}))),
              patch.object(search_options, "bind_cpus", tree_pool),
              patch.object(search_options, "parallel_rollout", rollout_pool),
              redirect_stderr(StringIO())):
            with search_options.search_evaluator(self.parser, args, engine, make_network=load_model) as evaluator:
                evaluator("state", ["action"])
        model.assert_called_once_with("state", ["action"])
        self.assertEqual(events, ["pin P", "start E", "load model", "stop E", "restore P"])
