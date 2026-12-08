"""Check vertical reference derivatives, sustained speed, and independent formation commands."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
package = ModuleType('trajectory_test_transport')
package.__path__ = [str(ROOT / 'omni_drones/envs/transport')]
sys.modules[package.__name__] = package
from trajectory_test_transport.vertical_trajectory import VerticalTrajectory

sys.path.insert(0, str(ROOT / 'scripts'))
from run_net_gate_vertical import PROFILES, profile_overrides


class VerticalTrajectoryTest(unittest.TestCase):
    def make_reference(self, label, **overrides):
        source = yaml.safe_load((ROOT / 'cfg/task/NetGateTrajectoryVertical.yaml').read_text())
        generated = source['trajectory']['generated']
        for override in profile_overrides(label):
            key, value = override.split('=', 1)
            generated[key.rsplit('.', 1)[-1]] = yaml.safe_load(value)
        generated.update(overrides)
        return VerticalTrajectory(SimpleNamespace(start_x=-15.0, finish_x=source['finish_x'], gates=source['gates'],
            trajectory=SimpleNamespace(generated=SimpleNamespace(**generated))))

    def test_continuity_and_sustained_speed(self):
        for label in PROFILES:
            with self.subTest(label=label):
                ref = self.make_reference(label)
                interior = ref.times[1:-1]
                np.testing.assert_allclose(ref.sample(interior-1e-7), ref.sample(interior+1e-7), atol=3e-6)
                time = np.linspace(*ref.climb_window, 1000)
                step = time[1] - time[0]
                self.assertGreater(step * np.count_nonzero(ref.sample(time)[:, 1, 2] >= 0.8 * ref.parameters['climb_m_s']), 0.4)
                if ref.descent_window:
                    ds = np.linspace(*ref.descent_window, 1000)
                    self.assertGreater((ds[1] - ds[0]) * np.count_nonzero(ref.sample(ds)[:, 1, 2] <= -0.8 * ref.parameters['descent_m_s']), 0.4)
                sample = ref.sample(time)
                np.testing.assert_allclose(((ref.sample(time + 1e-5) - ref.sample(time - 1e-5)) / 2e-5)[:, :2],
                                           sample[:, 1:], atol=2.5e-5)
                np.testing.assert_allclose(ref.sample(ref.times[-1])[1:], 0, atol=1e-10)

    def test_pose_independence_and_seed(self):
        tilted = self.make_reference('C16')
        equal = self.make_reference('C16', pitch_deg=0, roll_deg=0)
        repeat = self.make_reference('C16')
        different = self.make_reference('C16', seed=700)
        pts = np.array([[-.625,.625,0],[.625,.625,0],[-.625,-.625,0],[.625,-.625,0]])
        t = np.linspace(0, tilted.end, 3000)
        np.testing.assert_array_equal(tilted.sample(t), equal.sample(t))
        np.testing.assert_array_equal(tilted.sample(t), repeat.sample(t))
        self.assertGreater(abs(tilted.sample(t)-different.sample(t)).max(), 1e-8)
        self.assertGreater(abs(tilted.formation(t, pts, .55)[:, 0, :, 2]).max(), .1)
        np.testing.assert_allclose(equal.formation(t, pts, .55)[:, 0, :, 2], 0)
        self.assertGreater(min(tilted.check_gate_clearance(pts,.55,[1.60,3.60],.25,6.0,1.4)), .1)

    def test_individual_formation_pva_at_control_time(self):
        points = np.array([[-0.625, 0.625, 0], [0.625, 0.625, 0],
                           [-0.625, -0.625, 0], [0.625, -0.625, 0]])
        ref = self.make_reference('C20_short', width_scale=1.04, length_scale=1.08, yaw_deg=10)
        original = self.make_reference('C20_short')
        time = np.linspace(ref.pose_begin + 0.15, ref.pose_end - 0.15, 501)
        np.testing.assert_array_equal(ref.sample(time), original.sample(time))
        self.assertGreater(np.max(np.abs(ref.attitude(time)[:, 2])), 0.1)
        self.assertGreater(np.max(np.abs(ref.formation(time, points, 0.55)
                                         - original.formation(time, points, 0.55))), 0.1)

        def target(times):
            return ref.sample(times)[:, :, None, :] + ref.formation(times, points, 0.55)

        interval = 0.0002
        numerical = (target(time + interval) - target(time - interval)) / (2 * interval)
        np.testing.assert_allclose(numerical[:, :2], target(time)[:, 1:], atol=1e-3)

    def test_rejects_unreachable_acceleration(self):
        with self.assertRaisesRegex(ValueError, 'acceleration or jerk'):
            self.make_reference('C20', ramp_s=0.1)


if __name__ == '__main__':
    unittest.main()
