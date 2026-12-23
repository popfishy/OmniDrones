"""Regression checks for the active net configuration and shared MAPPO policy."""

import unittest

import torch

from omni_drones.learning import ALGOS
from omni_drones.learning.modules.distributions import TanhNormalWithEntropy
from omni_drones.learning.ppo.mappo import Actor, MAPPO, resolve_gae_parameters
from research.common.runtime import ROUTES, config


class NetLearningTest(unittest.TestCase):
    def test_net_runtime(self):
        cfg = config(2, 3, 13201, retain_entry_normal=True)
        self.assertIs(ALGOS[cfg.algo.name], MAPPO)
        self.assertEqual(resolve_gae_parameters(cfg.algo), (.999, .985))
        self.assertEqual(cfg.task.name, 'NetCaptureCube')
        self.assertEqual(cfg.task.drone_model.name, 'DifferentialUAV')
        self.assertEqual(cfg.task.drone_model.controller, 'LeePositionController')
        self.assertEqual(cfg.task.max_attachment_error, .12)
        self.assertEqual(cfg.task.max_virtual_edge_error, .40)
        self.assertEqual(cfg.task.assessment.high_speed_m_s, 4.5)
        self.assertEqual(cfg.sim.dt, .002)
        self.assertEqual(cfg.env.num_envs, 3)
        self.assertEqual([route['trajectory']['mid_vx_m_s'] for route in ROUTES], [1.15, 1.6, 4.45])

    def test_actor_minimum_std(self):
        actor = Actor(action_dim=4, initial_std=0.25, min_std=0.08)
        actor(torch.zeros(2, 8))
        actor.reset_output_parameters()
        with torch.no_grad():
            actor.actor_std.fill_(-20.0)
        _, scale = actor(torch.zeros(2, 8))
        assert torch.all(scale >= 0.08)

    def test_bounded_actions(self):
        dist = TanhNormalWithEntropy(
            loc=torch.zeros(4096, 4),
            scale=torch.full((4096, 4), 0.25),
            low=-1.0,
            high=1.0,
            event_dims=1,
        )
        actions = dist.rsample()
        assert (actions > -1.0).all() and (actions < 1.0).all()
        assert torch.isfinite(dist.log_prob(actions)).all()
        assert torch.isfinite(dist.entropy()).all()


if __name__ == '__main__':
    unittest.main()
