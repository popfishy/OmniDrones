from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'omni_drones/envs/transport'))
from cube_grid_contact import closest_segment_box, cube_grid_contact


class CubeGridContactTest(unittest.TestCase):
    def test_parallel_face_patch_does_not_swap_ends(self):
        heights = torch.linspace(-.0005,.0005,101,dtype=torch.float64)
        nodes = heights.new_tensor([[[-.12,0.,-.206],[.12,0.,-.206]]]).repeat(len(heights),1,1)
        nodes[:,1,2] += heights
        zero = torch.zeros_like(nodes[:,0])
        velocity = torch.zeros_like(nodes)
        velocity[:,1,2] = .5
        logs = []
        force,torque,reaction,depth,_ = cube_grid_contact(zero,torch.eye(3,dtype=nodes.dtype)[None],zero,zero,
            nodes,velocity,torch.tensor([[0,1]]),.2,.012,110.,2.2,.55,6.,contact_model='smooth',diagnostics=logs)
        self.assertLess(logs[0][:,0,15].diff().abs().max(),.01)
        self.assertLess(force[:,2].diff().abs().max(),.02)
        torch.testing.assert_close(depth,.006+heights.clamp_min(0.))
        torch.testing.assert_close(force,-reaction.sum(1))
        torch.testing.assert_close(torque,-torch.linalg.cross(nodes,reaction).sum(1))

    def test_tangential_impulse_does_not_reverse_slip(self):
        nodes = torch.tensor([[[-.12,0.,-.206],[.12,0.,-.206]]],dtype=torch.float64)
        zero = torch.zeros_like(nodes[:,0])
        velocity = nodes.new_tensor([.10,0.,1.]).expand_as(nodes)
        for period in (.001,.002):
            impulse = (period,nodes.new_full((1,2),100.),nodes.new_tensor([10.]),nodes.new_full((1,3),300.))
            force,torque,reaction,_,_ = cube_grid_contact(zero,torch.eye(3,dtype=nodes.dtype)[None],zero,zero,
                nodes,velocity,torch.tensor([[0,1]]),.2,.012,110.,2.2,.55,6.,contact_model='smooth',impulse=impulse)
            after = .10-period*force[0,0]*(50.+10.+300.*.206**2)
            self.assertGreaterEqual(after,-1.e-12)
            self.assertLess(after,.10)
            self.assertLess((reaction*velocity).sum(),0.)
            torch.testing.assert_close(force,-reaction.sum(1))
            torch.testing.assert_close(torque,-torch.linalg.cross(nodes,reaction).sum(1))

    def test_randomized_contact_is_local_and_passive(self):
        nodes = torch.tensor([[[-.3,.03,-.18],[.3,.03,-.18]]],dtype=torch.float64).repeat(4,1,1)
        velocity = nodes.new_tensor([.25,0.,.1]).expand_as(nodes)
        zero = nodes.new_zeros(4,3)
        factors = nodes.new_tensor([[1.,1.,1.],[1.1,1.,1.],[1.,.9,1.],[1.,1.,1.15]])
        force,torque,reaction,_,_ = cube_grid_contact(zero,torch.eye(3,dtype=nodes.dtype).expand(4,3,3),
            zero,zero,nodes,velocity,torch.tensor([[0,1]]),nodes.new_full((4,1,3),.2),.012,
            110.*factors[:,:1],2.2*factors[:,1:2],.55*factors[:,2:,None],6.,contact_model='smooth')
        torch.testing.assert_close(force,-reaction.sum(1))
        torch.testing.assert_close(torque,-torch.linalg.cross(nodes,reaction).sum(1))
        self.assertTrue(((velocity*reaction).sum((1,2))<0).all())
        self.assertGreater(force[1,2],force[0,2])
        self.assertLess(force[2,2],force[0,2])
        torch.testing.assert_close(force[3,2],force[0,2])
        torch.testing.assert_close(force[3,0],1.15*force[0,0])

    def test_smooth_contact_matches_cpp_and_preserves_reaction(self):
        import ctypes
        import subprocess
        import tempfile
        source = Path(__file__).resolve().parents[2] / 'omni_drones/planning/cpp/net_rollout.cpp'
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / 'rollout.so'
            subprocess.run(['g++', '-O2', '-std=c++17', '-shared', '-fPIC', '-I/usr/include/eigen3',
                            str(source), '-o', str(binary)], check=True)
            lib = ctypes.CDLL(str(binary))
            array_t = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
            lib.contact_box.argtypes = [array_t] * 10
            generator = torch.Generator().manual_seed(1234)
            edges_np = np.array([(r * 6 + c, r * 6 + c + 1) for r in range(6) for c in range(5)] +
                                [(r * 6 + c, (r + 1) * 6 + c) for c in range(6) for r in range(5)])
            edges = torch.tensor(edges_np)
            for trial in range(8):
                center = torch.randn(1, 3, generator=generator, dtype=torch.float64) * .05
                rotvec = torch.randn(3, generator=generator, dtype=torch.float64) * .35
                angle = rotvec.norm()
                axis = rotvec / angle
                K = torch.tensor([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]], dtype=torch.float64)
                rot = (torch.eye(3, dtype=torch.float64) + torch.sin(angle) * K + (1 - torch.cos(angle)) * (K @ K))[None]
                velocity = (torch.randn(1, 3, generator=generator, dtype=torch.float64) * .8)
                omega = (torch.randn(1, 3, generator=generator, dtype=torch.float64) * 1.2)
                nodes_local = (torch.rand(1, 36, 3, generator=generator, dtype=torch.float64) - .5) * .9
                nodes_local[..., 2] -= .22
                # put half the nodes near cube bottom for shared-knot contacts
                nodes_local[:, :18, 0] = torch.linspace(-.21, .21, 18, dtype=torch.float64)
                nodes_local[:, :18, 1] = .01 * torch.randn(18, generator=generator, dtype=torch.float64)
                nodes_local[:, :18, 2] = -.202 - .004 * torch.rand(18, generator=generator, dtype=torch.float64)
                nodes = nodes_local + center[:, None]
                speeds = torch.randn(1, 36, 3, generator=generator, dtype=torch.float64) * .7
                force, torque, reaction, depth, _ = cube_grid_contact(
                    center, rot, velocity, omega, nodes, speeds, edges, .2, .012, 110., 2.2, .55, 6.,
                    contact_model='smooth')
                torch.testing.assert_close(force, -reaction.sum(1), atol=1e-12, rtol=1e-12)
                arm_world = nodes - center[:, None]
                torch.testing.assert_close(torque, -torch.linalg.cross(arm_world, reaction).sum(1), atol=1e-12, rtol=1e-12)
                cf = np.zeros(3)
                ct = np.zeros(3)
                cr = np.zeros(108)
                cd = np.zeros(1)
                lib.contact_box(center.numpy().ravel().copy(), rot.numpy()[0].ravel().copy(),
                                velocity.numpy().ravel().copy(), omega.numpy().ravel().copy(),
                                nodes.numpy().ravel().copy(), speeds.numpy().ravel().copy(), cf, ct, cr, cd)
                np.testing.assert_allclose(force.numpy()[0], cf, atol=1e-9, rtol=1e-9)
                np.testing.assert_allclose(torque.numpy()[0], ct, atol=1e-9, rtol=1e-9)
                np.testing.assert_allclose(reaction.numpy()[0], cr.reshape(36, 3), atol=1e-9, rtol=1e-9)
                np.testing.assert_allclose(depth.item(), cd[0], atol=1e-12, rtol=0.)

            lib.contact_payload.argtypes = [array_t] * 12
            lib.contact_payload.restype = None
            lib.contact_step.argtypes = [array_t]*12+[ctypes.c_double,ctypes.c_double]
            lib.contact_step.restype = None
            edges[30:] = torch.stack((torch.arange(30), torch.arange(30)+6), dim=1)
            for shape in ([.225, .175, .21, 0.], [.175, .175, .175, 1.]):
                geometry = np.array(shape)
                memory = np.zeros(180)
                history = center.new_zeros(1, 60, 3)
                half = center.new_tensor(shape[:3])[None, None]
                sphere = torch.tensor([[bool(shape[-1])]])
                for gap in (.009, -.003, -.015, .025, .006):
                    nodes_local[..., 2] = -shape[2]-gap
                    nodes = center[:, None] + nodes_local @ rot.transpose(1, 2)
                    result = cube_grid_contact(center, rot, velocity, omega, nodes, speeds, edges,
                                               half, .012, 110., 2.2, .55, 6., history, sphere, contact_model='smooth')
                    lib.contact_payload(*(value.numpy().ravel() for value in (center,rot,velocity,omega,nodes,speeds)),
                                        cf, ct, cr, cd, geometry, memory)
                    for actual, expected in zip(result, (cf,ct,cr,cd)):
                        np.testing.assert_allclose(actual.numpy().ravel(), expected, atol=1e-8, rtol=1e-8)
                    np.testing.assert_allclose(history.numpy().ravel(), memory, atol=1e-9)
                    if gap>.012 or shape[-1]:
                        self.assertFalse(history.any())
                inverse = center.new_full((36,),100.)
                inverse[[0,5,30,35]] = 50.
                inertia = .2/3.*(half.square().sum()-half[0].square())
                if shape[-1]:
                    inertia.fill_(.08*shape[0]**2)
                for period in (.001,.002):
                    impulse = (period,inverse[edges],center.new_tensor([5.]),1./inertia)
                    result = cube_grid_contact(center,rot,velocity,omega,nodes,speeds,edges,half,.012,
                        110.,2.2,.55,6.,history,sphere,contact_model='smooth',impulse=impulse)
                    lib.contact_step(*(value.numpy().ravel() for value in (center,rot,velocity,omega,nodes,speeds)),
                                     cf,ct,cr,cd,geometry,memory,period,.2)
                    for actual,expected in zip(result,(cf,ct,cr,cd)):
                        np.testing.assert_allclose(actual.numpy().ravel(),expected,atol=1e-8,rtol=1e-8)

    def test_replay_orders_normals_and_requires_all_substeps(self):
        import tempfile
        from research.transport.prediction import contact_state, support_minimum
        edges = [(node,node+1) for node in range(36) if node%6 != 5]
        edges.extend((node,node+6) for node in range(30))
        state = np.arange(187, dtype=float)[None, None]
        shuffled = state.copy()
        shuffled[...,7:] = state[...,7:].reshape(60,3)[::-1].ravel()
        with tempfile.TemporaryDirectory() as folder:
            np.savez(Path(folder)/'contact.npz', state=shuffled, edges=np.array(edges)[::-1,::-1])
            np.testing.assert_array_equal(contact_state(Path(folder), {'contact_model':'smooth'}), state)
        predicted = np.ones((4,21))
        predicted[1,19] = .068
        self.assertEqual(support_minimum(predicted), .068)
        predicted[2,20] = 0.
        self.assertLessEqual(support_minimum(predicted), 0.)

    def test_smooth_contact_is_continuous_near_knot(self):
        axis = torch.tensor([0., 1., 1.], dtype=torch.float64) / 2**.5
        tangent = axis * torch.tensor([1., 1., -1.])
        knot = torch.tensor([0., .2, .2], dtype=torch.float64) + .011 * axis
        edges = torch.tensor([[0, 1], [0, 2], [0, 3]])
        zero = knot.new_zeros(1, 3)
        identity = torch.eye(3, dtype=knot.dtype)[None]
        previous = None
        worst_step = 0.
        for shift in torch.linspace(0., .002, 41, dtype=knot.dtype):
            ends = torch.stack([
                knot,
                knot + .25 * tangent - shift * axis,
                knot - .25 * tangent - shift * axis,
                knot + .25 * axis,
            ])[None]
            velocity = torch.zeros_like(ends)
            velocity[:, 0] = -.73 * axis
            result = cube_grid_contact(zero, identity, zero, zero, ends, velocity, edges,
                                       .2, .012, 110., 2.2, .55, 6., contact_model='smooth')
            force = result[0]
            if previous is not None:
                worst_step = max(worst_step, (force - previous).norm().item())
            previous = force
            torch.testing.assert_close(force, -result[2].sum(1), atol=1e-12, rtol=0.)
        self.assertLess(worst_step, .35)

    def test_smooth_activation_has_zero_slope_at_touch_boundary(self):
        zero = torch.zeros(1, 3, dtype=torch.float64)
        identity = torch.eye(3, dtype=torch.float64)[None]
        edges = torch.tensor([[0, 1]])
        forces = []
        for gap in (.2121, .212, .2115, .2105, .209):
            nodes = torch.tensor([[[-.05, 0., gap], [.05, 0., gap]]], dtype=torch.float64)
            speeds = torch.tensor([[[0., 0., -.3], [0., 0., -.3]]], dtype=torch.float64)
            forces.append(cube_grid_contact(zero, identity, zero, zero, nodes, speeds, edges,
                                            .2, .012, 110., 2.2, .55, 6., contact_model='smooth')[0][0, 2].item())
        self.assertEqual(forces[0], 0.)
        self.assertAlmostEqual(forces[1], 0., places=12)
        self.assertLess(forces[3], forces[2])
        self.assertLess(forces[4], forces[3])

    def test_smooth_contact_pushes_box_out_when_segment_penetrates(self):
        zero = torch.zeros(1, 3, dtype=torch.float64)
        identity = torch.eye(3, dtype=torch.float64)[None]
        edges = torch.tensor([[0, 1]])
        speeds = torch.zeros(1, 2, 3, dtype=torch.float64)
        for height in (-.201, -.199, -.19):
            nodes = torch.tensor([[[-.05, 0., height], [.05, 0., height]]], dtype=torch.float64)
            force = cube_grid_contact(zero, identity, zero, zero, nodes, speeds, edges,
                                      .2, .012, 110., 2.2, .55, 6., contact_model='smooth')[0]
            self.assertGreater(force[0, 2].item(), 0.)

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
