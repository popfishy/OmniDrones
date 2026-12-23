import unittest
from types import SimpleNamespace

import torch
from torch import nn

from omni_drones.learning.recurrent_residual_mappo import RecurrentResidual, returns, risk_targets
from omni_drones.controllers.net_unload import unload


class Base(nn.Module):
    def forward(self, obs):
        return obs[..., :3], torch.ones_like(obs[..., :3]) * .14


class RecurrentTest(unittest.TestCase):
    def test_unload_gate_and_limits(self):
        tip = torch.tensor([[.12, .04, .12, .04]]).repeat(5, 1)
        previous = tip.clone()
        released = torch.tensor([True, False, True, True, True])
        gains = torch.tensor([0., 3., 1., 3., 3.])
        elapsed = torch.tensor([.1, -.1, .1, .1, 1.3])
        output = unload(tip, previous, elapsed, released, gains, .008)
        self.assertFalse(output[[0, 1, 4]].any())
        torch.testing.assert_close(output[2], torch.tensor([3., -1., 3., -1.]))
        torch.testing.assert_close(output[3], torch.tensor([9., -1., 9., -1.]))

    def test_censored_horizons(self):
        valid = torch.arange(40)[:, None] < 9
        events = torch.zeros(40, 1, 5, dtype=torch.bool)
        events[8, 0, 1] = True
        events[9:, 0, 3] = True
        labels, mask = risk_targets(events, valid)
        self.assertEqual(labels[:5, 0, 1].sum(), 0)
        self.assertEqual(labels[5:9, 0, 1].sum(), 4)
        self.assertTrue(mask[8, 0, 1])
        self.assertFalse(mask[8, 0, 3])
        self.assertFalse(mask[9:].any())
        self.assertFalse(labels[..., 3::5].any())
        self.assertTrue(mask[0, 0, 11])

    def test_no_bootstrap_through_terminal(self):
        valid = torch.tensor([[True], [True], [False]])
        reward = torch.tensor([0., 25., 990.]).reshape(3, 1, 1)
        values = torch.tensor([0., 0., 90.]).reshape(3, 1, 1)
        _, targets = returns(reward, values, valid)
        torch.testing.assert_close(targets[:2, 0, 0], torch.tensor([.999 * .985, 1.]))

    def test_initial_action_and_sequence(self):
        actor = SimpleNamespace(module=[SimpleNamespace(module=Base())])
        policy = SimpleNamespace(actor=actor, critic=SimpleNamespace(module=nn.Linear(292, 4)))
        network = RecurrentResidual(policy)
        obs = torch.randn(10, 2, 4, 73)
        dist, _, logits = network(obs)
        torch.testing.assert_close(dist.mean, obs[..., :3])
        _, state, _ = network(obs[:5])
        _, _, tail = network(obs[5:], state)
        torch.testing.assert_close(logits[5:], tail)


if __name__ == '__main__':
    unittest.main()
