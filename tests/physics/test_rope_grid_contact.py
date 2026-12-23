"""Contact and passage checks for a grid with open holes."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'omni_drones/envs/transport'))
from rope_grid_contact import grid_clearance, rope_grid_contact


class RopeGridContactTest(unittest.TestCase):
    def setUp(self):
        self.nodes = torch.tensor([[[-.125, -.125, 0.], [.125, -.125, 0.],
                                    [-.125, .125, 0.], [.125, .125, 0.]]], dtype=torch.float64)
        self.edges = torch.tensor([[0, 1], [0, 2], [1, 3], [2, 3]])
        self.cells = torch.tensor([[0, 1, 2, 3]])

    def contact(self, position):
        center = self.nodes.new_tensor([position])
        return rope_grid_contact(center, torch.eye(3, dtype=center.dtype)[None], torch.zeros_like(center),
                                 torch.zeros_like(center), self.nodes, torch.zeros_like(self.nodes), self.edges,
                                 center.new_tensor([[0, 0, 0]]), center.new_tensor([[.05, .05, .06]]),
                                 .012, 110., 2.2, .55, 6.)

    def test_open_cell_has_no_support(self):
        center = self.nodes.new_tensor([[0., 0., .01]])
        clearance, inside = grid_clearance(center, self.nodes, self.cells)
        self.assertTrue(inside.item())
        torch.testing.assert_close(clearance, center[:, 2])
        force, torque, reaction, depth, _ = self.contact(center[0].tolist())
        self.assertFalse(force.any() or torque.any() or reaction.any() or depth.any())

    def test_contact_transfers_force_and_moment_to_edge(self):
        center = self.nodes.new_tensor([[.03, -.125, .05]])
        force, torque, reaction, depth, _ = self.contact(center[0].tolist())
        self.assertGreater(force[0, 2], 0.)
        self.assertGreater(depth.item(), 0.)
        self.assertFalse(reaction[:, 2:].any())
        torch.testing.assert_close(reaction.sum(1), -force)
        torch.testing.assert_close(torch.linalg.cross(self.nodes - center[:, None], reaction).sum(1), -torque)

    def test_warped_cell_passage(self):
        self.nodes[:, 3, 2] = .08
        center = self.nodes.new_tensor([[0., 0., -.01]])
        clearance, inside = grid_clearance(center, self.nodes, self.cells)
        self.assertTrue(inside.item())
        torch.testing.assert_close(clearance, center.new_tensor([-.03]))


if __name__ == '__main__':
    unittest.main()
