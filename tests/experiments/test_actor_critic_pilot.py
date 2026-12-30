from contextlib import redirect_stderr
from argparse import Namespace
from importlib.util import find_spec
from io import StringIO
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class ActorCriticPilotTests(unittest.TestCase):
    def test_rejects_repeated_seeds_and_training_overlap_in_either_eval_block(self):
        from benchmarks.training.actor_critic_pilot import main

        args = ["pilot", "--parent", "p", "--history", "h", "--out", "unused", "--train-start", "39600"]
        for extra in (["--seeds", "911", "911"], ["--eval-start", "39855"], ["--eval-start", "39399"],
                      ["--play-start", "-1"], ["--schedule-seed", "-1"]):
            with self.subTest(extra=extra), patch("sys.argv", args + extra), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)

    def test_freezing_play_and_schedule_seeds_keeps_deals_independent(self):
        from benchmarks.training.actor_critic_pilot import training_schedule

        self.assertEqual(training_schedule(Namespace(train_start=39600), 919), (39600, 39600, 919))
        args = Namespace(train_start=39600, play_start=36400, schedule_seed=901)
        self.assertEqual(training_schedule(args, 919), (39600, 36400, 901))
        self.assertEqual(training_schedule(args, 911), (39600, 36400, 901))
        args.play_start = args.schedule_seed = 0
        self.assertEqual(training_schedule(args, 919), (39600, 0, 0))

    def test_summary_uses_both_requested_seeds_and_paired_opponent_controls(self):
        from benchmarks.training.actor_critic_pilot import summarize

        scores = {"parent/rule": [-5, -3]}
        for seed, value in ((911, 1), (919, 3)):
            scores[f"actor-{seed}/parent"] = [value, value]
            scores[f"actor-{seed}/rule"] = [-3, -1]
            scores[f"actor-{seed}/history"] = [value, value]
            scores[f"control-{seed}/rule"] = [-3, -3]
            scores[f"control-{seed}/history"] = [0, 0]
        report = summarize([{"matches": scores}], seeds=(911, 919))
        self.assertEqual(report["by_seed"][919]["direct"][0], 3)
        self.assertEqual(report["combined"]["direct"][0], 2)
        self.assertEqual(report["combined"]["control_gain"][0], 1.5)
        self.assertEqual(report["combined"]["rule_gain"][0], 2)

    def test_each_training_seed_is_compared_to_its_own_frozen_parent(self):
        from benchmarks.training.actor_critic_pilot import summarize

        scores = {}
        for seed, direct, baseline in [(901, 3, -5), (907, -1, 1)]:
            scores[f"actor-{seed}/parent-{seed}"] = [direct, direct]
            scores[f"parent-{seed}/rule"] = [baseline, baseline]
            for opp in ("rule", "history"):
                scores[f"actor-{seed}/{opp}"] = [-3, -1]
                scores[f"control-{seed}/{opp}"] = [-5, -1]
        report = summarize([{"matches": scores}])
        self.assertEqual(report["by_seed"][901]["rule_gain"][0], 3)
        self.assertEqual(report["by_seed"][907]["rule_gain"][0], -3)
        self.assertEqual(report["combined"]["direct"][0], 1)
        self.assertEqual(report["combined"]["control_gain"][0], 1)
