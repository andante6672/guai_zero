from dataclasses import replace
from importlib.util import find_spec
import unittest

import numpy as np

from guai_zero.game import GamePlay, Observation, PASS
from guai_zero.training_data import Sample
from tests.fixtures import last_card_state


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class ActorCriticTests(unittest.TestCase):
    def setUp(self):
        import torch
        from guai_zero.network import PolicyValueNet

        torch.manual_seed(17)
        self.env = GamePlay()
        self.env.cur_state = last_card_state(self.env.engine)
        self.sample = Sample(self.env.observe(), tuple(self.env.get_legal_actions()),
                             np.array([0., 1.], dtype=np.float32), 1.)
        self.model = PolicyValueNet(hidden=8, reveal=False)

    def test_only_training_team_observations_and_actual_team_rewards(self):
        from guai_zero.learning.actor_critic import sample_game
        from guai_zero.network import NetEvaluator

        for team in (0, 1):
            rows = sample_game(self.env, NetEvaluator(self.model), lambda obs, actions: actions[0],
                               seed=12, team=team, rng=np.random.default_rng(5))
            self.assertTrue(rows)
            played = [(p, a) for p, a in self.env.history if p % 2 == team]
            for row in rows:
                self.assertIsInstance(row.position, Observation)
                self.assertFalse(row.position.history)
                self.assertEqual(row.position.player % 2, team)
                self.assertEqual(row.value, self.env.cur_state.value(team))
                self.assertGreater(len(row.actions), 1)
                self.assertEqual(row.policy.sum(), 1)
                self.assertIn((row.position.player, row.actions[row.policy.argmax()]), played)

    def test_explicit_leader_changes_first_seat_without_changing_deal(self):
        from guai_zero.learning.actor_critic import sample_game
        from guai_zero.network import NetEvaluator

        initial = self.env.reset(seed=12)
        actor = NetEvaluator(self.model)
        for leader, expected in ((None, 0), (4, 4)):
            with self.subTest(leader=leader):
                rows = sample_game(self.env, actor, lambda obs, actions: actions[0],
                                   seed=12, team=0, rng=np.random.default_rng(5), leader=leader)
                self.assertEqual(self.env.history[0][0], expected)
                self.assertEqual(rows[0].position.hand, initial.hands[expected])

    def test_signed_advantage_can_raise_or_lower_pass_probability(self):
        import torch
        from guai_zero.learning.actor_critic import update
        from guai_zero.network import NetEvaluator

        self.assertEqual(self.sample.actions[1], PASS)
        evaluator = NetEvaluator(self.model)
        for reward in (1, -1):
            before = evaluator(self.sample.position, self.sample.actions)[0][1]
            optimizer = torch.optim.SGD(self.model.policy_bias.parameters(), lr=0.1)
            update(self.model, optimizer, [replace(self.sample, value=reward)])
            after = evaluator(self.sample.position, self.sample.actions)[0][1]
            self.assertGreater((after - before) * reward, 0)

    def test_value_only_and_resume_match_uninterrupted_training(self):
        import torch
        from copy import deepcopy
        from guai_zero.learning.actor_critic import update

        optimizer = torch.optim.AdamW(self.model.parameters())
        initial = deepcopy(self.model.policy_bias.state_dict())
        update(self.model, optimizer, [self.sample], value_only=True)
        for k, v in initial.items():
            torch.testing.assert_close(v, self.model.policy_bias.state_dict()[k], atol=0, rtol=0)
        restored = deepcopy(self.model)
        other = torch.optim.AdamW(restored.parameters())
        other.load_state_dict(deepcopy(optimizer.state_dict()))
        update(self.model, optimizer, [self.sample])
        update(restored, other, [self.sample])
        for a, b in zip(self.model.parameters(), restored.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_rejects_full_state_and_soft_teacher_labels(self):
        import torch
        from guai_zero.learning.actor_critic import update

        optimizer = torch.optim.AdamW(self.model.parameters())
        for row in (replace(self.sample, position=self.env.cur_state),
                    replace(self.sample, policy=np.array([.5, .5]))):
            with self.assertRaises(ValueError):
                update(self.model, optimizer, [row])

    def test_opponent_baseline_weights_deals_equally_and_rejects_singletons(self):
        from guai_zero.learning.actor_critic import opponent_baselines

        returns = np.array([1., -1., 0., .5, -.5])
        labels = np.array([0, 1, 0, 1, 0])
        np.testing.assert_array_equal(opponent_baselines(returns, labels), [-.25, .5, .25, -1., .5])
        with self.assertRaisesRegex(ValueError, "at least two"):
            opponent_baselines(returns[:3], labels[:3])

    def test_external_baseline_follows_sorted_decisions_and_leaves_value_target_intact(self):
        from copy import deepcopy
        import torch
        from guai_zero.learning.actor_critic import update

        # The second row sorts first. The first is the only one with a policy choice.
        forced = replace(self.sample, actions=(PASS,), policy=np.ones(1), value=-1.)
        rows = [self.sample, forced]
        control = deepcopy(self.model)
        opt = torch.optim.SGD(self.model.parameters(), lr=0.1)
        stats = update(self.model, opt, rows, policy_baselines=np.array([1., 0.]))
        ref = update(control, torch.optim.SGD(control.parameters(), lr=0.1), rows, value_only=True)
        self.assertEqual(stats["policy"], 0.)
        self.assertEqual(stats["value"], ref["value"])
        for a, b in zip(self.model.parameters(), control.parameters()):
            torch.testing.assert_close(a, b)
        for bad in (np.array([1.]), np.array([0., np.nan])):
            with self.assertRaisesRegex(ValueError, "one finite"):
                update(self.model, opt, rows, policy_baselines=bad)
