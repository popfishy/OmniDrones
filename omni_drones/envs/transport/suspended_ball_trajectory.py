"""C² flight reference with a prescribed intermediate position and velocity."""

import numpy as np
from scipy.interpolate import BPoly, PPoly
from scipy.spatial.transform import Rotation

from .timed_trajectory import formation_profile


class SuspendedBallTrajectory:
    def __init__(self, task):
        cfg = task.trajectory
        x0, z0 = task.start_x, cfg.initial_height_m
        mid, end = cfg.mid_time_s, cfg.final_time_s
        vx, vz = cfg.mid_vx_m_s, cfg.mid_vz_m_s
        x, y, z = cfg.mid_x_m, cfg.mid_y_m, cfg.mid_height_m
        half = cfg.get('passage_half_time_s', 1.)
        lateral = cfg.get('approach_y_m', 0.)
        vy = cfg.get('mid_vy_m_s', 0.)
        final_y = y if cfg.get('final_y_m') is None else cfg.final_y_m
        self.times = np.array([0., 2., mid - half, mid, mid + half, end - 2.5, end])
        if np.any(np.diff(self.times) <= 0):
            raise ValueError('Trajectory key times must be strictly increasing')
        self.states = np.array([
            [[x0, 0, z0], [0, 0, 0], [0, 0, 0]],
            [[x0 + 0.4, 0, z0], [0.4, 0, 0], [0, 0, 0]],
            [[x - vx*half, y + lateral - vy*half/2, z - vz*half/2], [vx, 0, 0], [0, 0, 0]],
            [[x, y, z], [vx, vy, vz], [cfg.get(f'mid_a{a}_m_s2', 0.) for a in 'xyz']],
            [[x + vx*half, y + vy*half/2, z + vz*half/2], [vx, 0, 0], [0, 0, 0]],
            [[task.finish_x - 0.6, final_y, cfg.final_height_m], [0.55, 0, 0], [0, 0, 0]],
            [[task.finish_x, final_y, cfg.final_height_m], [0, 0, 0], [0, 0, 0]],
        ])
        if cfg.get('staged_speed_profile', False):
            entry_ramp, exit_ramp = cfg.approach_accel_s, cfg.exit_decel_s
            entry = x-vx*(half+entry_ramp/2)
            exit_x = x+vx*(half+exit_ramp/2)
            if not x0 < entry < x < exit_x <= task.finish_x:
                raise ValueError('Acceleration and braking do not fit in the configured room')
            # A cubic velocity transition with zero endpoint acceleration has
            # displacement equal to its mean velocity times the interval.
            start_ramp = mid-half-entry_ramp
            brake_end = mid+half+exit_ramp
            self.times = np.array([0., start_ramp, mid-half, mid, mid+half, brake_end, end])
            self.states[:, 0, 0] = [x0, entry, x-vx*half, x, x+vx*half, exit_x, task.finish_x]
            self.states[[1, 5], 1, 0] = 0.
            self.states[5, 0, 2] = cfg.final_height_m
            if np.any(np.diff(self.times) <= 0):
                raise ValueError('Staged speed profile needs strictly increasing key times')
        self.curve = BPoly.from_derivatives(self.times, self.states)
        turn = cfg.get('early_turn_y_m', 0.)
        if turn:
            early = (self.times[1]+self.times[2])/2
            turning_state = self.sample(early)
            turning_state[:, 1] = [turn, 0., 0.]
            self.states = np.insert(self.states, 2, turning_state, axis=0)
            self.times = np.insert(self.times, 2, early)
            self.curve = BPoly.from_derivatives(self.times, self.states)
        self.attitude_angles = np.deg2rad([cfg.roll_deg, cfg.pitch_deg, 0.0])
        self.scales = np.array([cfg.length_scale, cfg.width_scale, 1.0])
        self.maneuver_times = (mid - 2.5, mid + 2.0)
        self.mid = mid
        positions, speeds, _ = self.sample(np.linspace(0, end, 2000)).transpose(1, 0, 2)
        if speeds[:, 0].min() < -1e-6:
            raise ValueError('Forward reference cannot reverse')
        if positions[:, 2].min() < 1.0 or positions[:, 2].max() > task.ceiling_m - 1.2:
            raise ValueError('Net center reference leaves the vertical corridor')

    def sample(self, time):
        t = np.asarray(time).clip(self.times[0], self.times[-1])
        return np.stack([self.curve(t, nu=order) for order in range(3)], axis=-2)

    def pose_envelope(self, time):
        return 2 * (1 - formation_profile(time, (self.mid - 2.5, self.mid - 0.6),
                                          (self.mid + 0.6, self.mid + 2.0), 0.5)[..., 0])

    def attitude(self, time):
        return self.pose_envelope(time)[..., None] * self.attitude_angles

    def formation(self, time, points):
        def offsets(t):
            scale = 1 + self.pose_envelope(t)[..., None, None] * (self.scales - 1)
            rotation = Rotation.from_euler('xyz', self.attitude(t)).as_matrix()
            return np.einsum('tij,taj->tai', rotation, points * scale)

        dt = 0.001
        position = offsets(time)
        before, after = offsets(time - dt), offsets(time + dt)
        return np.stack((position, (after - before) / (2 * dt), (after + before - 2 * position) / dt**2), axis=1)

    def diagnostics(self):
        coefficients = [PPoly.from_bernstein_basis(BPoly(self.curve.c[..., axis], self.times)).c.tolist()
                        for axis in range(3)]
        return dict(times_s=self.times.tolist(), key_states_pva=self.states.tolist(),
                    power_coefficients_xyz=coefficients, maneuver_time_s=self.maneuver_times)
