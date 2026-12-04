"""Offline regression for the timed translation and formation references."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "omni_drones/envs/transport/timed_trajectory.py"
SPEC = importlib.util.spec_from_file_location("timed_trajectory", PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class TimedTrajectoryTest(unittest.TestCase):
    def setUp(self):
        with (ROOT / "cfg/task/NetGateTrajectory.yaml").open() as stream:
            self.config = yaml.safe_load(stream)["trajectory"]
        self.trajectory = MODULE.TimedTrajectory(
            self.config["waypoints"], self.config["initial_velocity"], self.config["final_velocity"]
        )

    def test_waypoints_and_continuity(self):
        np.testing.assert_allclose(
            self.trajectory.sample(self.trajectory.times)[:, 0], self.trajectory.waypoints[:, 1:], atol=1e-12
        )
        np.testing.assert_allclose(self.trajectory.sample([0, self.trajectory.times[-1]])[:, 1], 0, atol=1e-12)
        report = self.trajectory.diagnostics()
        self.assertLess(max(report["maximum_join_discontinuity_position_velocity_acceleration"]), 1e-12)
        self.assertGreaterEqual(report["minimum_forward_reference_m_s"], -1e-9)
        self.assertLess(report["peak_speed_m_s"], 1.25)
        self.assertLess(report["peak_acceleration_m_s2"], 0.7)

    def test_common_position_velocity_acceleration_curve(self):
        times = np.array([0.77, 3.25, 6.1, 9.8, 12.2, 17.3, 24.2, 31.1])
        before, after = self.trajectory.sample(times - 1e-4), self.trajectory.sample(times + 1e-4)
        diff = (after[:, :2] - before[:, :2]) / (2e-4)
        np.testing.assert_allclose(self.trajectory.sample(times)[:, 1:], diff, atol=1e-7)

    def test_formation_width_and_derivatives(self):
        contract, expand = self.config["shape_contract_s"], self.config["shape_expand_s"]
        compressed = self.config["compressed_scale"]
        moments = np.array([contract[0], *contract, (contract[1] + expand[0]) / 2, *expand, expand[1] + 1])
        profile = MODULE.formation_profile(moments, contract, expand, compressed)
        np.testing.assert_allclose(profile[:, 0], [1, 1, compressed, compressed, compressed, 1, 1])
        np.testing.assert_allclose(profile[:, 1:], 0, atol=1e-12)

    def test_rejects_non_increasing_times(self):
        with self.assertRaises(ValueError):
            MODULE.TimedTrajectory([[0, 0, 0, 0], [0, 1, 0, 0]], [0]*3, [0]*3)


if __name__ == "__main__":
    unittest.main()
