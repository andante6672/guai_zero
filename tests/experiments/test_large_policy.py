from importlib.util import find_spec
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch"), "PyTorch extra is optional")
class LargePolicyTests(unittest.TestCase):
    def test_train_deals_skip_development_ranges(self):
        from benchmarks.training.large_policy import deals, TRAIN_START, EXTRA_START, schedule

        jobs = list(deals(901, 16352, 64))
        self.assertEqual([job[1] for job in jobs], list(range(TRAIN_START+16352, TRAIN_START+16384))
                         + list(range(EXTRA_START, EXTRA_START+32)))
        self.assertEqual([job[2:] for job in jobs], [job[1:] for job in schedule(901, 16352, 64)])

    def test_cpu_pools_and_os_fallback(self):
        from benchmarks.training import large_policy as trial

        with patch.object(trial, "available_cpus", return_value=frozenset(range(6))), \
                patch.object(trial, "detect_cpu_pools", return_value=({0, 1, 2, 3}, {4, 5})):
            self.assertEqual(trial.topology(4, "auto")[0], [(0, 1, 2, 3)]*2 + [(4, 5)]*2)
            self.assertEqual(trial.topology(2, "p")[0], [(0, 1, 2, 3)]*2)
            self.assertEqual(trial.topology(2, "os")[0], [(), ()])
        with patch.object(trial, "available_cpus", side_effect=OSError):
            self.assertEqual(trial.topology(3, "auto")[0], [(), (), ()])

    def test_packed_logp_and_gradient_equal_independent_decisions(self):
        import torch
        from benchmarks.training.large_policy import chosen_logp

        scores = torch.tensor([20., 20., -100., -2., 3., 2., 8.], requires_grad=True)
        packed = chosen_logp(scores, torch.tensor([0, 0, 1, 1, 1, 2, 2]), torch.tensor([0, 3, 6]))
        expected = torch.stack([scores[:2].log_softmax(0)[0], scores[2:5].log_softmax(0)[1],
                                scores[5:].log_softmax(0)[1]])
        torch.testing.assert_close(packed, expected)
        adv = torch.tensor([.2, -.5, 1.])
        torch.testing.assert_close(torch.autograd.grad(packed @ adv, scores),
                                   torch.autograd.grad(expected @ adv, scores))

    def test_zero_start_and_trainable_encoders(self):
        import torch
        from benchmarks.training.large_policy import Residual, STATE_DIM, ACTION_DIM

        torch.manual_seed(901)
        net = Residual(32)
        states, actions = torch.randn(2, STATE_DIM), torch.randn(5, ACTION_DIM)
        owner = torch.tensor([0, 0, 1, 1, 1])
        z = net(states, actions, owner)
        self.assertEqual(z.count_nonzero().item(), 0)
        opt = torch.optim.Adam(net.parameters(), lr=3e-5)
        (z[0]-z[1]).backward()
        opt.step()
        opt.zero_grad()
        z = net(states, actions, owner)
        torch.testing.assert_close(z, torch.cat([net(states[0], actions[:2]), net(states[1], actions[2:])]))
        (z[0]-z[1]).backward()
        for block in (net.state, net.action):
            self.assertGreater(block[0].weight.grad.norm().item(), 0)
        self.assertLessEqual(z.abs().max().item(), .5)
