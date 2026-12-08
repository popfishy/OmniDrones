"""Offline checks of forest geometry, planning and time parameterization."""

from pathlib import Path
import sys
from types import ModuleType
import unittest

import numpy as np
from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[2]
package = ModuleType('forest_test_transport')
package.__path__ = [str(ROOT/'omni_drones/envs/transport')]
sys.modules[package.__name__] = package
from forest_test_transport.forest_course import ForestTrajectory, generate_map, geometric_corridor, plan_route
from forest_test_transport.gate_geometry import cylinder_clearance


class NetForestTest(unittest.TestCase):
    def test_sweep_catches_between_step_contact_and_keeps_component(self):
        lower = torch.tensor([[[-2.1,-.1,.8], [-2.1, .8,.8], [-2.1,-.1,6.1]]])
        upper = lower + .2
        end_lower, end_upper = lower + torch.tensor([4.,0,0]), upper + torch.tensor([4.,0,0])
        columns = torch.tensor([[[0.,0.,.3,6.0],[1.,2.,.4,6.0]]])
        clearance = cylinder_clearance(lower, upper, end_lower, end_upper, columns)
        self.assertEqual(tuple(clearance.shape), (1,3,2))
        torch.testing.assert_close(clearance[0,:,0], torch.tensor([-.3,.5,.1]))
        self.assertTrue((cylinder_clearance(lower, upper, lower, upper, columns)>0).all())
        self.assertTrue((cylinder_clearance(end_lower, end_upper, end_lower, end_upper, columns)>0).all())

    def test_same_spatial_route_different_timing(self):
        task = OmegaConf.load(ROOT/'cfg/task/NetForestLoaded.yaml')
        task.forest.difficulty = 'high'
        layout = generate_map(task, 260701)
        self.assertEqual(layout, generate_map(task, 260701))
        self.assertNotEqual(layout, generate_map(task, 260702))
        openings, reason = geometric_corridor(task, layout)
        self.assertIsNone(reason)
        path, reason = plan_route(task, layout, openings)
        self.assertIsNone(reason)
        slow = ForestTrajectory(path, task)
        task.forest.speed = 'fast'
        fast = ForestTrajectory(path, task)
        self.assertLess(np.diff(fast.entry_exit_times)[0], np.diff(slow.entry_exit_times)[0])
        self.assertGreater(28/np.diff(fast.entry_exit_times)[0], 1.5)
        for trajectory in (slow, fast):
            np.testing.assert_allclose(trajectory.sample([0., trajectory.times[-1]])[:, 1:], 0., atol=1e-9)
            time = np.linspace(3.2, trajectory.travel_end-.3, 499)
            derivative = (trajectory.sample(time+1e-5)-trajectory.sample(time-1e-5))/(2e-5)
            np.testing.assert_allclose(derivative[:, :2], trajectory.sample(time)[:, 1:], atol=1e-4)
            widths = trajectory.width(time)
            self.assertLess(widths.min(), .9)
            self.assertGreater(widths[-1], .99)


if __name__ == '__main__':
    unittest.main()
