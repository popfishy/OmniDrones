from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'omni_drones/envs/transport'))
from cube_grid_contact import closest_segment_box, cube_grid_contact


class CubeGridContactTest(unittest.TestCase):
    def test_joint_contact_counts_once_and_preserves_reaction(self):
        nodes = torch.tensor([[[.05,.07,-.208],[.25,.07,-.33],[-.16,.07,-.33],[.05,.25,-.33]]],dtype=torch.float64)
        zero = nodes.new_zeros(1,3)
        velocity = torch.zeros_like(nodes)
        velocity[:,0,2] = .6
        def contact(edges,shared):
            return cube_grid_contact(zero,torch.eye(3,dtype=nodes.dtype)[None],zero,zero,nodes,velocity,
                                     torch.tensor(edges),.2,.012,110.,2.2,.55,6.,shared_nodes=shared)
        edges = [[1,0],[0,2],[3,0]]
        single = contact(edges[:1],False)
        corrected = contact(edges,True)
        for actual,expected in zip(corrected,single):
            torch.testing.assert_close(actual,expected)
        force,torque,reaction,_,_ = corrected
        torch.testing.assert_close(contact(edges,False)[0],3.*force)
        torch.testing.assert_close(force,-reaction.sum(1))
        torch.testing.assert_close(torque,-torch.linalg.cross(nodes,reaction).sum(1))

    def test_mixed_solids_and_open_gaps(self):
        nodes = torch.tensor([[[-.3, .08, -.18], [.3, .08, -.18]]], dtype=torch.float64).repeat(3, 1, 1)
        half = nodes.new_tensor([[[.2, .2, .175]], [[.2, .2, .2]], [[.175, .175, .175]]])
        zero = nodes.new_zeros(3, 3)
        force, torque, reaction, depth, _ = cube_grid_contact(
            zero, torch.eye(3, dtype=nodes.dtype).expand(3, 3, 3), zero, zero, nodes, torch.zeros_like(nodes),
            torch.tensor([[0, 1]]), half, .012, 110., 2.2, .55, 6., spheres=torch.tensor([[False], [True], [True]]))
        torch.testing.assert_close(depth, nodes.new_tensor([.007, .212 - (.18**2 + .08**2)**.5, 0.]))
        torch.testing.assert_close(force, -reaction.sum(1))
        torch.testing.assert_close(torque, -torch.linalg.cross(nodes, reaction).sum(1))
        self.assertLess(force[1, 1], 0.)
        self.assertFalse(force[2].any())

    def test_cuboid_deepest_point(self):
        generator = torch.Generator().manual_seed(909)
        first, second = torch.rand(2, 128, 1, 3, generator=generator, dtype=torch.float64) - .5
        half = torch.rand(128, 1, 3, generator=generator, dtype=torch.float64) * .05 + .175
        fraction, normal, distance = closest_segment_box(first, second, half)
        path = first.lerp(second, torch.linspace(0., 1., 5001, dtype=first.dtype)[None, :, None])
        excess = path.abs() - half
        sampled = excess.clamp_min(0.).norm(dim=-1) + excess.amax(-1).clamp_max(0.)
        torch.testing.assert_close(sampled.amin(1), distance[:, 0], atol=.00018, rtol=0.)
        torch.testing.assert_close(normal.norm(dim=-1), torch.ones_like(distance))
        self.assertTrue(((fraction >= 0.) & (fraction <= 1.)).all())

    def test_face_edge_and_corner(self):
        first = torch.tensor([[.21, -.3, 0.], [.21, .21, -.3], [.21, .21, .21], [0., 0., -.3]], dtype=torch.float64)
        second = torch.tensor([[.21, .3, 0.], [.21, .21, .3], [.3, .3, .3], [0., 0., .3]], dtype=torch.float64)
        fraction, normal, distance = closest_segment_box(first, second, .2)
        torch.testing.assert_close(distance, first.new_tensor([.01, .01 * 2**.5, .01 * 3**.5, -.2]))
        torch.testing.assert_close(fraction, first.new_tensor([.5, .5, 0., .5]))
        torch.testing.assert_close(normal[:3].norm(dim=1), first.new_ones(3))

    def test_repeatable_under_reversing_edge_order(self):
        first = torch.tensor([[-.4, .13, .08], [.212, -.4, .1], [.22, .21, .03]], dtype=torch.float64)
        second = torch.tensor([[.4, .1, .1], [.212, .6, .1], [-.3, .220, .1]], dtype=torch.float64)
        fraction, normal, distance = closest_segment_box(first, second, .2)
        reverse, reverse_normal, reverse_distance = closest_segment_box(second, first, .2)
        torch.testing.assert_close(fraction, 1 - reverse, atol=1e-6, rtol=0.)
        torch.testing.assert_close(distance, reverse_distance)
        torch.testing.assert_close(normal, reverse_normal)

    def test_balanced_force_moment_and_no_filled_face(self):
        nodes = torch.tensor([[[-.30, .05, -.206], [.30, .05, -.206], [-.30, .4, -.206], [.30, .4, -.206]]], dtype=torch.float64)
        zero = nodes.new_zeros((1, 3))
        rotation = torch.eye(3, dtype=nodes.dtype)[None]
        edges = torch.tensor([[0, 1], [2, 3]])
        force, torque, reaction, depth, supported = cube_grid_contact(
            zero, rotation, zero, zero, nodes, torch.zeros_like(nodes), edges, .2, .012, 110., 2.2, .55, 6.)
        torch.testing.assert_close(depth, nodes.new_tensor([.006]))
        torch.testing.assert_close(force, nodes.new_tensor([[0., 0., .66]]))
        torch.testing.assert_close(reaction.sum(1), -force)
        torch.testing.assert_close(torch.linalg.cross(nodes, reaction).sum(1), -torque)
        self.assertTrue(supported.item())
        self.assertFalse(reaction[:, 2:].any().item())
        open_nodes = nodes.clone()
        open_nodes[:, :2, 1] = -.3
        self.assertEqual(cube_grid_contact(zero, rotation, zero, zero, open_nodes, torch.zeros_like(nodes), edges,
                         .2, .012, 110., 2.2, .55, 6.)[0].norm().item(), 0.)

    def test_entry_normal_does_not_flip_inside_cube(self):
        nodes = torch.tensor([[[-.1, .19, 0.], [.1, .19, 0.]]], dtype=torch.float64)
        zero = nodes.new_zeros((1, 3))
        entry = nodes.new_tensor([[[0., -1., 0.]]])
        result = cube_grid_contact(zero, torch.eye(3, dtype=nodes.dtype)[None], zero, zero, nodes,
            torch.zeros_like(nodes), torch.tensor([[0, 1]]), .2, .012, 110., 2.2, .55, 6., entry)
        self.assertGreater(result[0][0, 1], 0.)

    def test_oriented_box_matches_rotated_forces_and_moments(self):
        nodes = torch.tensor([[[-.30, .05, -.206], [.30, .05, -.206]]], dtype=torch.float64)
        zero = nodes.new_zeros((1, 3))
        identity = torch.eye(3, dtype=nodes.dtype)[None]
        rotation = nodes.new_tensor([[[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]])
        edges = torch.tensor([[0, 1]])
        args = (.2, .012, 110., 2.2, .55, 6.)
        force, torque, reaction, depth, _ = cube_grid_contact(zero, identity, zero, zero, nodes,
                                                              torch.zeros_like(nodes), edges, *args)
        turned = nodes @ rotation.transpose(-1, -2)
        actual = cube_grid_contact(zero, rotation, zero, zero, turned, torch.zeros_like(turned), edges, *args)
        torch.testing.assert_close(actual[0], (rotation @ force[..., None]).squeeze(-1))
        torch.testing.assert_close(actual[1], (rotation @ torque[..., None]).squeeze(-1))
        torch.testing.assert_close(actual[2], reaction @ rotation.transpose(-1, -2))
        torch.testing.assert_close(actual[3], depth)


if __name__ == '__main__':
    unittest.main()
