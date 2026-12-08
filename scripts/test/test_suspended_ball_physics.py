"""Independent suspension/contact checks for the suspended-sphere experiment."""

import importlib.util
from pathlib import Path
import unittest

import torch

MODULE = Path(__file__).resolve().parents[2] / 'omni_drones/envs/transport/suspended_ball_physics.py'
SPEC = importlib.util.spec_from_file_location('suspended_ball_physics', MODULE)
PHYSICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PHYSICS)


class SuspendedBallPhysicsTest(unittest.TestCase):
    def test_suspension_equilibrium_unloading_and_horizontal_deflection(self):
        anchor = torch.tensor([[0., 0., 6.5]], dtype=torch.float64)
        position = torch.tensor([[0., 0., 3.25]], dtype=torch.float64)
        still = torch.zeros_like(position)
        rest = 3.25 - 0.04 * 9.81 / 36
        _, static = PHYSICS.suspension_force(position, still, anchor, rest, 36, 1.6)
        _, lifting = PHYSICS.suspension_force(position, torch.tensor([[0., 0., 0.3]]), anchor, rest, 36, 1.6)
        _, displaced = PHYSICS.suspension_force(position + torch.tensor([[0.2, 0., 0.]]), still, anchor, rest, 36, 1.6)
        torch.testing.assert_close(static, static.new_tensor([0.3924]))
        self.assertEqual(lifting.item(), 0.)
        self.assertGreater(displaced.item(), 0.45)

    def test_surface_uses_actual_nodes_and_distributes_equal_reaction(self):
        nodes = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]]])
        topology = torch.tensor([[0, 1, 2], [3, 2, 1]])
        center = nodes.new_tensor([[0.5, 0.5, 0.10]])
        empty = torch.zeros_like(center)
        force, _, reaction, depth = PHYSICS.sphere_contact(
            center, empty, empty, nodes, torch.zeros_like(nodes), topology, 0.13, 55, 1, 0.55,
        )
        torch.testing.assert_close(depth, depth.new_tensor([0.03]))
        torch.testing.assert_close(force, force.new_tensor([[0., 0., 1.65]]))
        torch.testing.assert_close(reaction.sum(1), -force)
        self.assertEqual((reaction[0, :, 2] != 0).sum().item(), 2)
        force, _, _, depth = PHYSICS.sphere_contact(
            center + nodes.new_tensor([[0., 0., 0.5]]), empty, empty, nodes, torch.zeros_like(nodes),
            topology, 0.13, 55, 1, 0.55,
        )
        self.assertEqual(depth.item(), 0.)
        self.assertFalse(force.any())


if __name__ == '__main__':
    unittest.main()
