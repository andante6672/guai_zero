from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from guai_zero.encoder.features import ACTION_DIM, STATE_DIM
from guai_zero.game import GamePlay


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class NetworkTests(unittest.TestCase):
    def test_action_readout_ignores_padding_and_preserves_zero_start(self):
        import torch
        from guai_zero.network import PolicyValueNet

        torch.manual_seed(67)
        net = PolicyValueNet(8, reveal=False).requires_grad_(False)
        states = torch.randn(2, STATE_DIM)
        actions = torch.randn(2, 4, ACTION_DIM)
        mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
        weights = torch.zeros(8, requires_grad=True)
        original, value = net(states, actions, mask)
        logits, new_value = net(states, actions, mask, residual=weights)
        self.assertTrue(torch.equal(original, logits))
        self.assertTrue(torch.equal(value, new_value))
        logits[:, 0].sum().backward()
        self.assertGreater(weights.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        changed, _ = net(states, actions, mask, residual=weights.grad)
        self.assertFalse(torch.equal(original[mask], changed[mask]))
        actions[~mask] = 1000
        again, _ = net(states, actions, mask, residual=weights.grad)
        torch.testing.assert_close(changed, again)
        self.assertTrue((again.softmax(-1)[~mask] == 0).all())

    def test_pass_head_separates_gate_from_card_count_and_respects_mask(self):
        import torch
        from guai_zero.encoder.features import CURRENT_SEATS, LAST_SEATS, N_FACES
        from guai_zero.network import PolicyValueNet, load_checkpoint, save_checkpoint

        states = torch.zeros(5, STATE_DIM)
        states[:, CURRENT_SEATS.start] = 1
        states[:2, LAST_SEATS.start + 1] = 1
        states[2:4, LAST_SEATS.start + 2] = 1
        actions = torch.zeros(5, 3, ACTION_DIM)
        actions[:, 1, N_FACES] = 1
        actions[:, 2, 0] = 1 / 3
        mask = torch.tensor([[True, True, True], [True, True, False], [True, True, True],
                             [False, True, False], [True, False, True]])
        model = PolicyValueNet(8, reveal=False)
        model.enable_remaining_hand()
        original, value = model(states, actions, mask)
        model.enable_pass_head()
        with torch.no_grad():
            model.pass_head.weight.zero_()
            model.pass_head.bias.copy_(torch.tensor([1., -1.]))
        logits, after = model(states, actions, mask)
        probs = logits.softmax(1)
        torch.testing.assert_close(after, value)
        torch.testing.assert_close(logits[-1], original[-1])
        torch.testing.assert_close(probs[:3, 1], torch.tensor([-1., -1., 1.]).sigmoid())
        self.assertEqual(probs[3].tolist(), [0., 1., 0.])
        self.assertTrue((probs[~mask] == 0).all())
        torch.testing.assert_close(logits[0, [0, 2]], original[0, [0, 2]])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "pass.pt"
            save_checkpoint(path, model)
            restored = load_checkpoint(path)
        torch.testing.assert_close(restored(states, actions, mask)[0], logits)

    def test_pass_head_joint_loss_matches_binary_and_conditional_losses(self):
        import torch
        from torch.nn import functional as F
        from guai_zero.encoder.features import N_FACES
        from guai_zero.network import PolicyValueNet

        model = PolicyValueNet(8, reveal=False)
        model.enable_pass_head()
        states = torch.zeros(3, STATE_DIM)
        actions = torch.zeros(3, 3, ACTION_DIM)
        actions[:2, 0, N_FACES] = 1
        actions[:, 2, 1] = 1 / 3
        logits, _ = model(states, actions)
        gate = model.pass_head(model.state_embedding(states))[:2, 0]
        target = torch.tensor([0, 2, 1])
        joint = F.cross_entropy(logits, target, reduction="sum")
        separate = (F.binary_cross_entropy_with_logits(gate, torch.tensor([1., 0.]), reduction="sum")
                    + F.cross_entropy(logits[1:2, 1:], torch.tensor([1]))
                    + F.cross_entropy(logits[2:], target[2:]))
        torch.testing.assert_close(joint, separate)
        params = [model.pass_head.bias, model.action_embedding[0].weight, model.state_embedding[0].bias]
        torch.testing.assert_close(torch.autograd.grad(joint, params, retain_graph=True),
                                   torch.autograd.grad(separate, params))

    def test_remaining_faces_match_physical_subtraction_for_all_seats(self):
        import torch
        from guai_zero.encoder.features import N_FACES, action_features, state_features
        from guai_zero.game import Action, PASS
        from guai_zero.game.hand_code import compress_hand, subtract
        from guai_zero.network import remaining_faces
        from tests.fixtures import cards

        held = compress_hand(cards("H7 H7 C7 S2 D2 BJ SJ"))
        moves = [PASS] + [Action.from_cards(cards(s)) for s in ("H7", "C7", "H7 H7", "D2 BJ SJ")]
        states = []
        for seat in range(6):
            state = GamePlay().reset(13, leader=seat)
            hands = list(state.hands)
            hands[seat] = held
            states.append(state_features(replace(state, hands=tuple(hands))))
        actions = torch.from_numpy(action_features(moves)).expand(6, -1, -1)
        rest = remaining_faces(torch.from_numpy(np.stack(states)), actions)
        for i, move in enumerate(moves):
            expected = subtract(held, move.cards)
            packed = state_features(replace(state, hands=(expected, *state.hands[1:])))[:N_FACES]
            torch.testing.assert_close(rest[:, i], torch.from_numpy(packed).expand(6, -1))

    def test_remaining_columns_start_neutral_train_and_round_trip(self):
        import torch
        from guai_zero.encoder.features import action_features, observation_features
        from guai_zero.network import PolicyValueNet, load_checkpoint, save_checkpoint
        from tests.fixtures import last_card_state

        env = GamePlay()
        env.cur_state = last_card_state(env.engine)
        states = torch.from_numpy(observation_features(env.observe())[None])
        actions = torch.from_numpy(action_features(env.get_legal_actions())[None])
        torch.manual_seed(901)
        model = PolicyValueNet(16, reveal=False)
        model.enable_context_weights()
        model.split_policy_bias()
        old = model(states, actions)
        model.enable_remaining_hand()
        model.enable_remaining_hand()
        scores, value = model(states, actions)
        torch.testing.assert_close((scores, value), old)
        self.assertEqual(scores.shape, (1, 2))
        (scores[0, 0] - scores[0, 1]).backward()
        weights = model.action_embedding[0].weight
        self.assertGreater(weights.grad[:, ACTION_DIM:].abs().sum().item(), 0)
        with torch.no_grad():
            weights[:, ACTION_DIM:].copy_(weights.grad[:, ACTION_DIM:])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "remaining.pt"
            save_checkpoint(path, model)
            restored = load_checkpoint(path)
        self.assertTrue(restored.uses_remaining_hand)
        self.assertFalse(restored.reveal)
        torch.testing.assert_close(restored(states, actions), model(states, actions))

    def test_context_weights_start_neutral_and_can_move_pass_both_ways(self):
        import torch
        from guai_zero.network import NetEvaluator, PolicyValueNet, load_checkpoint, save_checkpoint
        from tests.fixtures import last_card_state

        env = GamePlay()
        env.cur_state = last_card_state(env.engine)
        obs, moves = env.observe(), env.get_legal_actions()
        self.assertTrue(moves[1].is_pass)
        model = PolicyValueNet(8, reveal=False)
        net = NetEvaluator(model)
        original, value = net(obs, moves)
        model.enable_context_weights()
        np.testing.assert_array_equal(net(obs, moves)[0], original)
        for sign in (-1, 1):
            with torch.no_grad():
                model.context_weights[2, 2] = sign
            probs, after = net(obs, moves)
            self.assertGreater(sign * (probs[1] - original[1]), 0.)
            self.assertTrue(np.all(probs > 0))
            self.assertEqual(after, value)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "policy.pt"
            for split in (False, True):
                if split:
                    model.split_policy_bias()
                save_checkpoint(path, model)
                restored = NetEvaluator(load_checkpoint(path))
                np.testing.assert_array_equal(restored(obs, moves)[0], net(obs, moves)[0])

    def test_policy_mask_excludes_padding_and_value_has_one_entry_per_state(self):
        import torch

        from guai_zero.network import PolicyValueNet

        model = PolicyValueNet(hidden=8)
        states = torch.zeros((2, STATE_DIM))
        actions = torch.zeros((2, 3, ACTION_DIM))
        mask = torch.tensor([[True, False, False], [True, True, False]])
        logits, values = model(states, actions, mask)
        probabilities = logits.softmax(-1)
        self.assertEqual(probabilities.shape, (2, 3))
        self.assertEqual(values.shape, (2,))
        torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(2))
        self.assertTrue(torch.all(probabilities[~mask] == 0))
        self.assertTrue(torch.all(values.abs() <= 1))

    def test_hidden_evaluator_requires_the_acting_players_observation(self):
        from guai_zero.network import NetEvaluator, PolicyValueNet

        env = GamePlay()
        state = env.reset()
        actions = env.get_legal_actions()[:3]
        evaluator = NetEvaluator(PolicyValueNet(hidden=8, reveal=False))
        with self.assertRaisesRegex(ValueError, "requires a player observation"):
            evaluator(state, actions)
        with self.assertRaisesRegex(ValueError, "acting player"):
            evaluator(env.observe(player=1), actions)
        probabilities, value = evaluator(env.observe(), actions)
        self.assertEqual(probabilities.shape, (3,))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=6)
        self.assertTrue(-1 <= value <= 1)

    def test_hidden_policy_ignores_a_swap_of_unseen_hands(self):
        from guai_zero.network import NetEvaluator, PolicyValueNet

        env = GamePlay()
        state = env.reset(seed=17, leader=0)
        observation = env.observe()
        actions = env.get_legal_actions()
        evaluator = NetEvaluator(PolicyValueNet(hidden=8, reveal=False))
        policy, value = evaluator(observation, actions)

        hand_1, hand_2 = state.hands[1:3]
        self.assertNotEqual(hand_1, hand_2)
        env.cur_state = replace(state, hands=(state.hands[0], hand_2, hand_1, *state.hands[3:]))
        self.assertEqual(env.observe(), observation)
        self.assertEqual(env.get_legal_actions(), actions)
        swapped_policy, swapped_value = evaluator(env.observe(), env.get_legal_actions())
        np.testing.assert_array_equal(swapped_policy, policy)
        self.assertEqual(swapped_value, value)

    def test_checkpoint_preserves_network_mode_size_and_predictions(self):
        from guai_zero.network import NetEvaluator, PolicyValueNet, load_checkpoint, save_checkpoint

        env = GamePlay()
        env.reset()
        observation = env.observe()
        actions = env.get_legal_actions()[:3]
        model = PolicyValueNet(hidden=8, reveal=False)
        expected_policy, expected_value = NetEvaluator(model)(observation, actions)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "network.pt"
            save_checkpoint(checkpoint, model)
            restored = load_checkpoint(checkpoint)
        self.assertEqual(restored.hidden, 8)
        self.assertFalse(restored.reveal)
        policy, value = NetEvaluator(restored)(observation, actions)
        np.testing.assert_array_equal(policy, expected_policy)
        self.assertEqual(value, expected_value)

    def test_split_policy_bias_preserves_initial_predictions_and_round_trips(self):
        import torch
        from guai_zero.network import NetEvaluator, PolicyValueNet, load_checkpoint, save_checkpoint
        from tests.fixtures import last_card_state

        env = GamePlay()
        env.cur_state = last_card_state(env.engine)
        obs, moves = env.observe(), env.get_legal_actions()
        model = PolicyValueNet(hidden=8, reveal=False)
        before, value = NetEvaluator(model)(obs, moves)
        model.split_policy_bias()
        after, new_value = NetEvaluator(model)(obs, moves)
        np.testing.assert_allclose(before, after, atol=1e-6)
        self.assertEqual(value, new_value)
        with torch.no_grad():
            model.policy_bias.weight[2].add_(1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "split.pt"
            save_checkpoint(path, model)
            restored = load_checkpoint(path)
        self.assertFalse(restored.reveal)
        torch.testing.assert_close(model.policy_bias.weight, restored.policy_bias.weight)
        np.testing.assert_array_equal(NetEvaluator(model)(obs, moves)[0],
                                      NetEvaluator(restored)(obs, moves)[0])

    def test_table_context_routes_bias_without_filtering_candidate_actions(self):
        import torch
        from guai_zero.encoder.features import observation_features
        from guai_zero.network import PolicyValueNet

        env = GamePlay()
        env.reset(leader=3)
        obs = env.observe()
        states = torch.from_numpy(np.stack([
            observation_features(replace(obs, last_non_pass_player=last)) for last in (-1, 5, 0)
        ]))
        model = PolicyValueNet(hidden=8, reveal=False)
        model.split_policy_bias()
        actions = torch.zeros(3, 2, ACTION_DIM)
        mask = torch.tensor([[True, False], [True, True], [True, True]])
        initial, values = model(states, actions, mask)
        with torch.no_grad():
            model.policy_bias.bias.add_(torch.tensor([1., 2., 3.]))
        changed, new_values = model(states, actions, mask)
        torch.testing.assert_close(changed[:, 0] - initial[:, 0], torch.tensor([1., 2., 3.]))
        torch.testing.assert_close(new_values, values)
        self.assertEqual((changed.softmax(1) > 0).tolist(), mask.tolist())
