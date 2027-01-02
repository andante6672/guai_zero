from dataclasses import replace
from importlib.util import find_spec
import unittest

from guai_zero.game import Action, GamePlay
from tests.fixtures import cards


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class ConditionalTests(unittest.TestCase):
    def setUp(self):
        import torch
        from benchmarks.training.singleton_pilot import SingletonPolicy
        from guai_zero.network import PolicyValueNet

        torch.manual_seed(907)
        self.parent = SingletonPolicy(PolicyValueNet(8, reveal=False),
                                      dict(singleton=-.4, rank_sum=.45, split_cost=.6))
        env = GamePlay()
        env.cur_state = env.engine.from_hands([cards(h) for h in
            ("H4 S5 C5", "S6", "S7", "S8", "S9", "S10")], last_player=5,
            last_action=Action.from_cards(cards("S3")))
        self.obs, self.moves = env.observe(), env.get_legal_actions()

    def test_zero_matches_parent_and_adjusts_only_split_logits(self):
        import numpy as np
        import torch
        from benchmarks.training.conditional_pilot import ConditionalPolicy

        for variant in ("S", "N8", "N32", "N128", "A8", "I128"):
            actor = ConditionalPolicy(self.parent, variant)
            for obs in (self.obs, replace(self.obs, last_non_pass_player=2)):
                expected, value = self.parent(obs, self.moves)
                probs, v = actor(obs, self.moves)
                np.testing.assert_array_equal(probs, expected)
                self.assertEqual(value, v)
            with torch.no_grad():
                (actor.head.weight if variant == "S" else actor.head[-1].bias).fill_(-.5)
            for obs in (self.obs, replace(self.obs, last_non_pass_player=2)):
                scores, _, base, splits = actor.scores(obs, self.moves)
                self.assertTrue(torch.equal(scores, base + .5 * splits))

    def test_output_then_hidden_gradient_and_toy_fit(self):
        import torch
        from benchmarks.training.conditional_pilot import ConditionalPolicy

        actor = ConditionalPolicy(self.parent, "N8")
        optimizer = torch.optim.Adam(actor.head.parameters(), lr=.05)
        _, _, _, d = actor.scores(self.obs, self.moves)
        target = d.bool()
        start = actor(self.obs, self.moves)[0][target.numpy()].sum()
        for i in range(20):
            optimizer.zero_grad(set_to_none=True)
            scores, _, _, _ = actor.scores(self.obs, self.moves)
            (-scores.softmax(0)[target].sum().log()).backward()
            self.assertGreater(actor.head[-1].weight.grad.norm(), 0)
            self.assertEqual(bool(actor.head[0].weight.grad.norm()), i > 0)
            optimizer.step()
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in actor.model.parameters()))
        self.assertGreater(actor(self.obs, self.moves)[0][target.numpy()].sum(), start + .2)
        no_split = [m for m, split in zip(self.moves, target) if not split]
        optimizer.zero_grad(set_to_none=True)
        actor.scores(self.obs, no_split)[0].log_softmax(0)[0].backward()
        self.assertTrue(all(p.grad.norm() == 0 for p in actor.head.parameters()))

    def test_low_temperature_sampling_and_score_gradient_match(self):
        import numpy as np
        import torch
        from unittest.mock import patch
        from benchmarks.training import conditional_pilot as trial

        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                trial.ConditionalPolicy(self.parent, "S", invalid)
        actor = trial.ConditionalPolicy(self.parent, "S", .3)
        scores, _, base, splits = actor.scores(self.obs, self.moves)
        expected = (base / .3).softmax(0)
        self.assertTrue(torch.equal(scores, base))
        np.testing.assert_array_equal(actor(self.obs, self.moves)[0], expected.numpy())

        def one_turn(play, *_):
            self.assertIn(play(self.obs, self.moves), self.moves)
            return (4, 0)

        with patch.object(trial, "GamePlay") as env, patch.object(trial.np.random, "default_rng") as rng:
            game = env.return_value
            game.cur_state.value.return_value = .5
            game.run_episode.side_effect = one_turn
            chosen = int(splits.argmax())
            rng.return_value.choice.return_value = chosen
            _, gradients, count, metrics = trial.rollout(actor, None, 901, 120000, 0)
            np.testing.assert_allclose(rng.return_value.choice.call_args.kwargs["p"],
                                       expected.numpy(), rtol=1e-6)
        self.assertEqual(count, 1)
        self.assertLess(metrics[-1], 1e-6)
        analytic = (expected.dot(splits) - splits[chosen]) / .3
        self.assertAlmostEqual(gradients[0].item(), analytic.item(), places=5)

    def test_schedule_is_invariant_to_update_frequency(self):
        from collections import Counter
        from benchmarks.training.conditional_pilot import schedule, TRAIN_START

        large = list(schedule(901, 0, 64))
        self.assertEqual([row[0] for row in large], list(range(TRAIN_START, TRAIN_START+64)))
        for start in range(0, 64, 16):
            block = list(schedule(901, start, 16))
            self.assertEqual(block, large[start:start+16])
            counts = Counter((team, name) for _, team, name in block)
            self.assertEqual(len(counts), 6)
            self.assertGreaterEqual(min(counts.values()), 2)

    def test_action_control_masks_state_during_calibration_and_training(self):
        import torch
        from benchmarks.training.action_control import ConditionalPolicy, correction_stats

        actor = ConditionalPolicy(self.parent, "A128", .3)
        with torch.no_grad():
            actor.head[-1].weight.fill_(.1)
        _, _, state, action, d = self.parent.scores(self.obs, self.moves, return_embeddings=True)
        features = torch.cat((state.expand_as(action), action, d[:, None]), -1)
        stats = correction_stats(actor, features)
        features[:, :state.numel()] += 100
        self.assertEqual(stats, correction_stats(actor, features))
        logits, _, base, _ = actor.scores(self.obs, self.moves)
        features[:, :state.numel()] = 0
        torch.testing.assert_close(logits, base - d * actor.head(features).flatten())
        logits.sum().backward()
        grad = actor.head[0].weight.grad
        self.assertEqual(grad[:, :state.numel()].count_nonzero(), 0)
        self.assertGreater(grad[:, state.numel():].count_nonzero(), 0)

    def test_interaction_training_and_calibration_use_the_same_product(self):
        import torch
        from benchmarks.training.action_control import ConditionalPolicy, correction_stats, interaction_stats

        actor = ConditionalPolicy(self.parent, "I128", .3)
        _, _, s, a, d = self.parent.scores(self.obs, self.moves, return_embeddings=True)
        features = torch.cat((s.expand_as(a), a, d[:, None]), -1)
        optimizer = torch.optim.Adam(actor.head.parameters(), lr=.001)
        for i in range(2):
            optimizer.zero_grad()
            logits, _, base, _ = actor.scores(self.obs, self.moves)
            expected = actor.head(torch.cat((s * a * 10., a, d[:, None]), -1)).flatten()
            torch.testing.assert_close(logits, base - d * expected)
            self.assertAlmostEqual(correction_stats(actor, features)["mean"], expected.detach().mean().item())
            logits.sum().backward()
            self.assertGreater(actor.head[-1].weight.grad.norm(), 0)
            self.assertEqual(bool(actor.head[0].weight.grad[:, :s.numel()].norm()), i > 0)
            optimizer.step()
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in actor.model.parameters()))
        mixed = features.clone()
        mixed[0, :s.numel()] += 1
        pairs = [(0, a[1])]
        self.assertGreater(interaction_stats(actor, mixed, pairs)["gap_change_rms"], 0)
        actor = ConditionalPolicy(self.parent, "A128", .3)
        with torch.no_grad():
            actor.head[-1].weight.fill_(.1)
        self.assertEqual(interaction_stats(actor, mixed, pairs)["gap_change_rms"], 0)

    def test_action_control_pairs_greedy_only_deals(self):
        from benchmarks.training.action_control import summarize

        row = {}
        for seed, n in (("901", 2), ("907", 0)):
            row[seed] = {}
            for name, value in (("P", 0), ("A128", 1), ("N128", n), ("I128", 3)):
                scores = dict(parent=[value, value], rule=[value, value], history=[0, 0])
                row[seed][name] = scores
                if name != "P":
                    row[seed][name + "-centered"] = scores
        result = summarize([dict(rows=row)])["N128-minus-A128-centered"]
        self.assertEqual(result["901"]["gain"], [.5, .5, .5])
        self.assertEqual(result["combined"]["gain"], [0, 0, 0])
        self.assertNotIn("sample_gain", result["combined"])
        compare = summarize([dict(rows=row)], ("A128", "N128", "I128"))
        self.assertEqual(compare["I128-minus-A128"]["combined"]["direct"], [2, 2, 2])
        self.assertEqual(compare["I128-minus-N128-centered"]["907"]["gain"], [1.5, 1.5, 1.5])

    def test_temperature_control_separates_training_and_evaluation_temperatures(self):
        from pathlib import Path
        from unittest.mock import patch
        import torch
        from benchmarks.training import temperature_control as trial

        out = Path("trial")
        self.assertEqual(trial.snapshot(out, "T03", 901, 256, False),
                         trial.REFERENCE / "I128-16-901/256.pt")
        self.assertEqual(trial.snapshot(out, "T01", 901, 256, False), out / "I128-16-901/256.pt")
        self.assertEqual(trial.snapshot(out, "T03", 901, 16, True),
                         out / "reference/I128-16-901/progress.pt")
        base = trial.ConditionalPolicy(self.parent, "S", .1)
        heads = []
        for value in (.3, .1):
            actor = trial.ConditionalPolicy(self.parent, "I128", value)
            with torch.no_grad():
                actor.head[-1].bias.fill_(value)
            heads.append({"head": actor.head.state_dict()})
        means = {901: {"T03": .2, "T01": .05}}
        with patch.object(trial, "SEEDS", (901,)), patch.object(trial.torch, "set_num_threads"), \
                patch.object(trial, "setup", return_value=(base, {}, {})), \
                patch.object(trial.torch, "load", side_effect=heads), \
                patch.object(trial.dev, "players", create=True), patch.object(trial.dev, "sampled_deals", create=True):
            trial.initialize(out, 256, means, False, ("T03", "T01"))
            players, _ = trial.dev.players[901]
            self.assertTrue(all(p.temperature == .1 for p in players.values()))
            for name, expected in (("T03", .3), ("T01", .1), ("T03-centered", .1), ("T01-centered", .05)):
                self.assertAlmostEqual(players[name].head[-1].bias.item(), expected)

    def test_checkpoint_retries_replace_and_preserves_previous_on_failure(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import torch
        from benchmarks.training import conditional_pilot as trial

        with TemporaryDirectory() as directory, patch.object(trial.time, "sleep"):
            path = Path(directory) / "progress.pt"
            trial.save(path, {"offset": 16})
            original = Path.replace
            names = []

            def busy(candidate, target):
                names.append(candidate)
                if len(names) < 3:
                    raise PermissionError("busy")
                return original(candidate, target)

            with patch.object(Path, "replace", busy):
                trial.save(path, {"offset": 32})
                trial.save(path, {"offset": 48})
            self.assertEqual(len(names), 4)
            self.assertNotEqual(names[0], names[-1])
            self.assertFalse(list(path.parent.glob("*.tmp")))
            with patch.object(Path, "replace", side_effect=PermissionError("busy")) as blocked:
                with self.assertRaisesRegex(PermissionError, "busy"):
                    trial.save(path, {"offset": 64})
            self.assertEqual(blocked.call_count, 8)
            self.assertEqual(torch.load(path, weights_only=True)["offset"], 48)
            copy, = path.parent.glob("*.tmp")
            self.assertEqual(torch.load(copy, weights_only=True)["offset"], 64)

    def test_interrupted_batch_replays_from_committed_checkpoint(self):
        from argparse import Namespace
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import torch
        from benchmarks.training import conditional_pilot as trial

        def setup(*_):
            return trial.ConditionalPolicy(self.parent, "A128", .3), {}, {}

        def step(actor, enemies, optimizer, seed, offset, games):
            optimizer.zero_grad()
            actor.head[-1].bias.sum().backward()
            optimizer.step()
            return dict(games=offset+games)

        with TemporaryDirectory() as directory, patch.object(trial, "setup", setup), \
                patch.object(trial, "update", step), patch.object(trial.torch, "set_num_threads"):
            args = Namespace(out=Path(directory), target=16, parent=None, temperature=.3)
            task = (args, 907, "A128", 16)
            trial.fit(task)
            path = args.out / "A128-16-907/progress.pt"
            path.with_suffix(".tmp").write_bytes(b"incomplete")
            args.target = 32
            trial.fit(task)
            saved = torch.load(path, weights_only=True)
            self.assertEqual(saved["log"], [{"games": 16}, {"games": 32}])
            self.assertEqual(saved["offset"], 32)
            self.assertEqual(next(iter(saved["optimizer"]["state"].values()))["step"].item(), 2)
            self.assertEqual(path.with_suffix(".tmp").read_bytes(), b"incomplete")

    def test_development_pairs_before_resampling_and_rejects_control_drift(self):
        from copy import deepcopy
        from benchmarks.training import conditional_eval as dev

        rows = []
        for i in range(dev.DEALS):
            row = {}
            for seed, sign in (("901", 1), ("907", -1)):
                parent = dict(parent=[1, -1], history=[1, 1], rule=[0, 0])
                actor = dict(parent=[sign * 2, 0], history=[1, 3], rule=[0, 2])
                if i < dev.SAMPLED:
                    for scores in (parent, actor):
                        scores.update({"sample_" + k: v for k, v in scores.items()})
                row[seed] = {"P": parent, "N8-16": actor}
            rows.append(dict(deal=dev.DEV_START + i, rows=row))
        previous = deepcopy(rows)
        for row in previous:
            for seed in row["rows"].values():
                seed["N8-16"]["rule"] = [-1, -1]
        metrics = dev.summarize(rows, previous)["N8-16"]
        self.assertEqual(metrics["combined"]["direct"], [0, 0, 0])
        self.assertEqual(metrics["901"]["direct"], [1, 1, 1])
        self.assertEqual(metrics["combined"]["gain"], [1, 1, 1])
        self.assertEqual(metrics["combined"]["delta_gain"], [1, 1, 1])
        self.assertAlmostEqual(metrics["combined"]["sample_gain"][0], 2/3, places=5)
        self.assertAlmostEqual(metrics["combined"]["greedy_gain"][0], 2/3, places=5)
        for row in rows[dev.SAMPLED:]:
            for seed in row["rows"].values():
                for scores in seed.values():
                    scores.update({"sample_" + k: v for k, v in scores.items()})
                seed["N8-16"]["sample_rule"] = [-1, -1]
        full = dev.summarize(rows, None)["N8-16"]["combined"]
        self.assertAlmostEqual(full["sample_gain"][0], 1/6, places=5)
        self.assertEqual(full["sample_gap"][0], -.5)
        previous[0]["rows"]["901"]["P"]["rule"] = [2, 2]
        with self.assertRaises(ValueError):
            dev.summarize(rows, previous)

    def test_advantage_sign_and_equal_game_weight(self):
        import numpy as np
        import torch
        from unittest.mock import patch
        from benchmarks.training import conditional_pilot as trial

        actor = trial.ConditionalPolicy(self.parent, "S")
        optimizer = torch.optim.SGD(actor.head.parameters(), lr=1.)

        def fake_rollout(actor, opponent, seed, deal, team):
            # The longer game has a positive terminal margin and a positive score gradient.
            sign = 1 if team else -1
            return .5 * sign, (torch.tensor([[float(sign)]]),), 1 + team, np.zeros(6)

        with patch.object(trial, "rollout", fake_rollout):
            trial.update(actor, dict.fromkeys(trial.OPPONENTS), optimizer, 901, 0, 16)
        self.assertAlmostEqual(actor.head.weight.item(), (12 * .6 + 4 * (2/3)) / 16, places=6)
