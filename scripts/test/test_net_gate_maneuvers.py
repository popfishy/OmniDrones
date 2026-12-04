"""Offline regression for the complete maneuver family and independent time scaling."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ModuleType('trajectory_test_transport')
PACKAGE.__path__ = [str(ROOT / 'omni_drones/envs/transport')]
sys.modules[PACKAGE.__name__] = PACKAGE
SPEC = spec_from_file_location(f'{PACKAGE.__name__}.spatial_trajectory', Path(PACKAGE.__path__[0]) / 'spatial_trajectory.py')
MODULE = module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class SpatialTrajectoryTest(unittest.TestCase):
    def setUp(self):
        cfg = ROOT / 'cfg/task'
        self.base = yaml.safe_load((cfg / 'NetGateTrajectoryManeuver.yaml').read_text())['trajectory']['generated']
        self.routes = yaml.safe_load((cfg / 'NetGateTrajectoryManeuverLevels.yaml').read_text())

    def generate(self, kind, **changed):
        profile = self.routes[kind]
        finish = profile['wide_x'] + 4
        params = dict(self.base, kind=kind, speed_m_s=profile['speed'], timing=profile['timing'],
                      amplitude=profile['amplitude'], recovery_margin_m=profile.get('recovery_margin', 2.4))
        params.update(changed)
        return MODULE.build_trajectory(SimpleNamespace(start_x=-15, finish_x=finish,
            gates=[[-9, 0], [profile['wide_x'], 0]], trajectory=SimpleNamespace(generated=params)))

    def test_all_presets_check_bounds_and_derivatives(self):
        pairs = np.array([[-0.625, 0.625, 0], [0.625, 0.625, 0], [-0.625, -0.625, 0], [0.625, -0.625, 0]])
        self.assertEqual(len(self.routes), 8)
        for kind in self.routes:
            with self.subTest(kind=kind):
                track = self.generate(kind)
                diag = track.diagnostics()
                self.assertLessEqual(diag['peak_speed_m_s'], track.parameters['speed_m_s'] + 1e-5)
                self.assertLessEqual(diag['peak_vertical_speed_m_s'], track.parameters['vertical_speed_m_s'] + 1e-5)
                self.assertLessEqual(diag['peak_normal_accel_m_s2'], track.parameters['lateral_accel_m_s2'] + 1e-5)
                self.assertLessEqual(diag['peak_tangential_accel_m_s2'], track.parameters['tangential_accel_m_s2'] + 1e-5)
                self.assertGreater(min(track.check_gate_clearance(pairs, 0.55, [1.6, 3.6], 0.25, 6.0, 1.4)), 0.13)
                t = np.r_[np.linspace(0.02, track.times[-1] - 0.02, 240), track.maneuver_times]
                delta = 1e-4
                left, right = track.sample(t - delta), track.sample(t + delta)
                np.testing.assert_allclose((right[:, :2] - left[:, :2]) / (2*delta), track.sample(t)[:, 1:], atol=3e-4)

    def test_retime_leaves_path_and_seed_is_reproducible(self):
        first = self.generate('s_left')
        same = self.generate('s_left')
        slower = self.generate('s_left', speed_m_s=1.55, timing='late_surge')
        alternate = self.generate('s_left', seed=661)
        np.testing.assert_array_equal(first.waypoints, same.waypoints)
        np.testing.assert_array_equal(first.waypoints[:, 1:], slower.waypoints[:, 1:])
        self.assertGreater(slower.times[-1], first.times[-1])
        self.assertGreater(np.abs(first.path.controls - alternate.path.controls).max(), 0.005)

    def test_loop_directions(self):
        helix = self.generate('helix')
        figure_eight = self.generate('figure_eight')
        def roll(track):
            return np.rad2deg(track.attitude(np.linspace(*track.maneuver_times, 1000))[:, 0])
        self.assertGreater(roll(helix).max(), 10)
        self.assertGreater(roll(figure_eight).max(), 14)
        self.assertLess(roll(figure_eight).min(), -14)


if __name__ == '__main__':
    unittest.main()
