from dataclasses import replace
from importlib.util import find_spec
import unittest

import numpy as np

from guai_zero.game import GamePlay, Observation


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class TeamCriticTests(unittest.TestCase):
    def test_no_hidden_hands_reach_the_actor_or_masked_critic(self):
        import torch
        from guai_zero.network import NetEvaluator, PolicyValueNet
        from guai_zero.learning.team_critic import MODES, TeamCritic, team_features

        torch.manual_seed(8)
        env = GamePlay()
        state = env.reset(91, leader=3)
        actor = NetEvaluator(PolicyValueNet(8, reveal=False))
        obs, moves = env.observe(), env.get_legal_actions()
        policy, value = actor(obs, moves)
        models = {m: TeamCritic(m) for m in MODES}
        for seats, hidden in [((1, 5), ("self",)), ((0, 2), ("self", "team"))]:
            a, b = seats
            hands = list(state.hands)
            hands[a], hands[b] = hands[b], hands[a]
            other = replace(state, hands=tuple(hands))
            env.cur_state = other
            self.assertEqual(env.observe(), obs)
            new, v = actor(env.observe(), env.get_legal_actions())
            np.testing.assert_array_equal(new, policy)
            self.assertEqual(v, value)
            self.assertFalse(np.array_equal(team_features(state), team_features(other)))
            for mode in hidden:
                np.testing.assert_array_equal(models[mode].predict([state]), models[mode].predict([other]))
            self.assertNotEqual(models["full"].predict([state])[0], models["full"].predict([other])[0])
        with self.assertRaises(ValueError):
            actor(state, moves)

    def test_critic_canonicalizes_seats_and_excludes_terminal_states(self):
        from guai_zero.learning.team_critic import team_features

        state = replace(GamePlay().reset(9), last_non_pass_player=2, finish_order=(3, 4))
        rotated = replace(state, curr_player=5, hands=state.hands[1:] + state.hands[:1],
                          last_non_pass_player=1, finish_order=(2, 3))
        np.testing.assert_array_equal(team_features(state), team_features(rotated))
        with self.assertRaises(ValueError):
            team_features(replace(state, terminal=True))

    def test_snapshot_capture_preserves_trajectory_and_team_perspective(self):
        import torch
        from guai_zero.learning.actor_critic import sample_game
        from guai_zero.network import NetEvaluator, PolicyValueNet

        torch.manual_seed(11)
        actor = NetEvaluator(PolicyValueNet(8, reveal=False))
        for team in (0, 1):
            env, plain = GamePlay(), GamePlay()
            states = []
            def play(game, snapshots):
                return sample_game(game, actor, lambda obs, moves: moves[0], team=team, seed=32,
                                   rng=np.random.default_rng(9), critic_states=snapshots)
            rows = play(env, states)
            play(plain, None)
            self.assertEqual(plain.history, env.history)
            self.assertEqual(len(rows), len(states))
            self.assertEqual({s.curr_player for s in states}, {team, team+2, team+4})
            for state, row in zip(states, rows):
                self.assertIsInstance(row.position, Observation)
                self.assertEqual(row.position.hand, state.hands[state.curr_player])
                self.assertEqual(row.position.player, state.curr_player)
                self.assertEqual(row.value, env.cur_state.value(team))
                self.assertEqual(row.actions, tuple(env.engine.get_legal_actions(state)))

    def test_actor_step_keeps_external_critic_frozen(self):
        import torch
        from guai_zero.learning.actor_critic import sample_game, update
        from guai_zero.network import NetEvaluator, PolicyValueNet
        from guai_zero.learning.team_critic import TeamCritic

        torch.manual_seed(2)
        net = PolicyValueNet(8, reveal=False)
        critic = TeamCritic("full").eval()
        before = [p.detach().clone() for p in critic.parameters()]
        states = []
        rows = sample_game(GamePlay(), NetEvaluator(net), lambda obs, moves: moves[0],
                           seed=65, team=0, rng=np.random.default_rng(3), critic_states=states)
        update(net, torch.optim.AdamW(net.parameters()), rows, policy_baselines=critic.predict(states))
        self.assertIsNotNone(net.policy_bias.weight.grad)
        for old, new in zip(before, critic.parameters()):
            self.assertIsNone(new.grad)
            self.assertTrue(torch.equal(old, new))

    def test_paired_comparison_clusters_seeds_and_sides_by_deal(self):
        from benchmarks.training.team_critic_pilot import paired, SEEDS

        def result(deal, offset):
            matches = {f"actor-{s}/{opp}": [deal + offset, -deal + offset]
                       for s in SEEDS for opp in ("rule", "history", f"parent-{s}")}
            return dict(seed=deal, matches=matches)

        data = {mode: [result(i, j) for i in (1, 2)] for j, mode in enumerate(("self", "team", "full"))}
        self.assertEqual(paired(data)["full_vs_self"]["pool"], [2., 2., 2.])
        data["full"].reverse()
        with self.assertRaises(ValueError):
            paired(data)
