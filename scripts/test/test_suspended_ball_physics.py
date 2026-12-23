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
    def test_normal_force_diagnostics_do_not_include_friction_or_change_contact(self):
        nodes = torch.tensor([[[0., 0., 0.], [1., 0., 0.]]])
        center = nodes.new_tensor([[.2, 0., .03]])
        args = (center, center.new_tensor([[1., 0., 0.]]), torch.zeros_like(center), nodes,
                torch.zeros_like(nodes), torch.tensor([[0, 1]]), .13, 55, 1, .55)
        diagnostics = {}
        original = PHYSICS.sphere_contact(*args, rope_radius=.012)
        measured = PHYSICS.sphere_contact(*args, rope_radius=.012, diagnostics=diagnostics)
        torch.testing.assert_close(original, measured)
        torch.testing.assert_close(measured[-1], center.new_tensor([3.]))
        self.assertGreater(measured[0].norm().item(), measured[-1].item())
        self.assertEqual(diagnostics['edge'].item(), 0)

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

    def test_strand_contact_distributes_reaction_and_moment(self):
        nodes = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]]])
        edges = torch.tensor([[0, 1], [0, 2], [1, 3], [2, 3]])
        center = nodes.new_tensor([[0.25, 0., 0.112]])
        empty = torch.zeros_like(center)
        force, moment, reaction, depth, _, _ = PHYSICS.sphere_contact(
            center, empty, empty, nodes, torch.zeros_like(nodes), edges, 0.13, 55, 1, 0.55, rope_radius=.012,
        )
        torch.testing.assert_close(depth, depth.new_tensor([0.03]))
        torch.testing.assert_close(force, force.new_tensor([[0., 0., 1.65]]))
        torch.testing.assert_close(reaction.sum(1), -force)
        torch.testing.assert_close(torch.linalg.cross(nodes - center[:, None], reaction).sum(1), -moment, atol=1e-7, rtol=0.)
        self.assertEqual((reaction[0, :, 2] != 0).sum().item(), 2)

    def test_small_sphere_can_pass_through_hole(self):
        nodes = torch.tensor([[[0., 0., 0.], [.25, 0., 0.], [0., .25, 0.], [.25, .25, 0.]]])
        edges = torch.tensor([[0, 1], [0, 2], [1, 3], [2, 3]])
        for height in (.05, 0., -.05):
            center = nodes.new_tensor([[.125, .125, height]])
            zeros = torch.zeros_like(center)
            force, _, reaction, depth, _, _ = PHYSICS.sphere_contact(
                center, zeros, zeros, nodes, torch.zeros_like(nodes), edges, .10, 55, 1, .55, rope_radius=.012,
            )
            self.assertEqual(depth.item(), 0.)
            self.assertFalse(force.any())
            self.assertFalse(reaction.any())


if __name__ == '__main__':
    unittest.main()
