from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from omni_drones.planning.net_attachment import PROFILES
from omni_drones.planning.net_dynamics import CORNERS, EDGES, REST, equilibrium

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'omni_drones/envs/transport'))
from cube_grid_contact import (carrier_clearance, cube_grid_contact, payload_escape, payload_extent,
                               payload_inertia, seat_on_segments)


class TransportPayloadTest(unittest.TestCase):
    def setUp(self):
        self.nodes = torch.tensor(REST).repeat(3, 1, 1)
        self.edges = torch.tensor(EDGES)
        self.half = self.nodes.new_tensor([[[.2, .2, .2]], [[.175, .225, .185]], [[.175] * 3]])
        self.spheres = torch.tensor([[False], [False], [True]])
        self.rotation = torch.eye(3, dtype=self.nodes.dtype).repeat(3, 1, 1)
        self.offset = self.nodes.new_zeros((3, 3))

    def contact(self, position):
        zero = torch.zeros_like(position)
        return cube_grid_contact(position, self.rotation, zero, zero, self.nodes, torch.zeros_like(self.nodes),
                                 self.edges, self.half, .012, 110., 2.2, .55, 6., spheres=self.spheres,
                                 contact_model='smooth')

    def test_solid_mass_properties(self):
        cases = [dict(shape=shape, dimensions=(half[0] * 2).tolist(), mass_kg=mass)
                 for half, shape, mass in zip(self.half, ('cube', 'box', 'sphere'), (.1, .2, .3))]
        np.testing.assert_allclose(payload_inertia(cases[0]), [.1 * .4**2 / 6] * 3)
        np.testing.assert_allclose(payload_inertia(cases[1]), np.array([.45**2 + .37**2, .35**2 + .37**2,
                                                                       .35**2 + .45**2]) * .2 / 12)
        np.testing.assert_allclose(payload_inertia(cases[2]), [.3 * .175**2 * .4] * 3)
        with self.assertRaises(ValueError):
            payload_inertia(dict(cases[1], shape='sphere'))

    def test_first_tangent_to_open_grid(self):
        position, clearance = seat_on_segments(self.nodes, self.edges, self.offset, self.rotation,
                                               self.half, self.spheres, .012)
        heights = self.nodes.new_tensor([.212, .197, ((.175 + .012)**2 - .125**2)**.5])
        torch.testing.assert_close(position[:, 2], heights, atol=1e-6, rtol=0.)
        self.assertLess(clearance.abs().max(), 1e-6)
        self.assertFalse(self.contact(position)[0].any())
        position[:, 2] -= .006
        force, _, reaction, depth, supported = self.contact(position)
        self.assertTrue(supported.all())
        self.assertTrue(((depth > 0.) & (depth <= .006)).all())
        torch.testing.assert_close(force, -reaction.sum(1))

    def test_eccentric_tilted_loads_are_local_to_each_net(self):
        sag = equilibrium(REST[CORNERS], 80., connector=PROFILES['D'])
        self.nodes[:] = self.nodes.new_tensor(sag)
        self.nodes[1] += self.nodes.new_tensor([80., -80., 3.2])
        self.nodes[2] += self.nodes.new_tensor([-80., 80., 3.5])
        self.offset[:, :2] = self.nodes.new_tensor([[.03, 0.], [-.018, .024], [.01, -.02]])
        self.rotation[:] = self.nodes.new_tensor(Rotation.from_euler('xyz', [[15., -15., -174.],
            [-15., 15., 91.], [0., 0., 127.]], degrees=True).as_matrix())
        position, clearance = seat_on_segments(self.nodes, self.edges, self.offset, self.rotation,
                                               self.half, self.spheres, .012)
        self.assertLess(clearance.abs().max(), 1e-6)
        torch.testing.assert_close((position - self.nodes.mean(1))[:, :2], self.offset[:, :2])
        self.assertFalse(self.contact(position)[0].any())
        shifted = position - self.nodes.new_tensor([0., 0., .006])
        force, torque, reaction, _, supported = self.contact(shifted)
        self.assertTrue(supported.all())
        torch.testing.assert_close(force, -reaction.sum(1))
        torch.testing.assert_close(torque, -torch.linalg.cross(self.nodes - shifted[:, None], reaction).sum(1))
        self.nodes[0, :, 2] += .29
        reset, _ = seat_on_segments(self.nodes, self.edges, self.offset, self.rotation,
                                    self.half, self.spheres, .012)
        torch.testing.assert_close(reset[1:], position[1:])
        self.assertAlmostEqual(float(reset[0, 2] - position[0, 2]), .29)

    def test_bounds_clearance_and_escape_match_shape(self):
        self.rotation[:] = self.nodes.new_tensor(Rotation.from_euler('z', [45., 90., 45.], degrees=True).as_matrix())
        extent = payload_extent(self.rotation, self.half, self.spheres)
        torch.testing.assert_close(extent, self.nodes.new_tensor([[.2 * 2**.5, .2 * 2**.5, .2],
                                                                   [.225, .175, .185], [.175] * 3]))
        local = self.nodes.new_tensor([[[.4, .4, 0.]]]).expand(3, 1, 3)
        clearance = carrier_clearance(local, self.half, self.spheres)
        torch.testing.assert_close(clearance[:, 0], self.nodes.new_tensor([.2 * 2**.5,
            (.225**2 + .175**2)**.5, .4 * 2**.5 - .175]))
        center = self.nodes.new_tensor([[0., 0., -.21], [.9, 0., -.22], [0., 0., -.19]])
        self.nodes[1, 0, 2] = -.1
        escape = payload_escape(center, extent, self.nodes, center.new_zeros(3), .012)
        self.assertEqual(escape.tolist(), [[False, False], [False, True], [True, False]])

    def test_small_objects_do_not_bridge_open_hole(self):
        self.half.fill_(.08)
        for height in (.1, 0., -.1):
            self.offset[:, 2] = height
            force, torque, reaction, depth, supported = self.contact(self.offset)
            for value in (force, torque, reaction, depth, supported):
                self.assertFalse(value.any())

    def test_vertical_cushion_is_neutral_before_weighing(self):
        from research.transport.seating import cushion_height
        seconds = np.arange(0., 5., .008)
        height = cushion_height(seconds)
        rate = np.gradient(height, .008)
        acceleration = np.gradient(rate, .008)
        self.assertAlmostEqual(height.min(), -.3276)
        self.assertLessEqual(abs(rate).max(), .5461)
        self.assertLessEqual(abs(acceleration).max(), 2.6)
        for value in (height, rate, acceleration):
            self.assertFalse(value[seconds >= 3.2].any())
            self.assertEqual(value[0], 0.)
