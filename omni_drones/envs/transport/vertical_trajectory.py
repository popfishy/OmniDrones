"""Timed flight references with prescribed climb and descent velocities."""

from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
from scipy.interpolate import BPoly, PPoly
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from .timed_trajectory import formation_profile


class VerticalTrajectory:
    """Quintic Hermite segments constrained by positions, velocities, and accelerations."""

    def __init__(self, task):
        cfg = task.trajectory.generated
        self.parameters = OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else vars(cfg).copy()
        self.parameters['kind'] = cfg.kind
        if cfg.kind not in ('climb', 'reversal', 'combined'):
            raise ValueError(f'Unknown vertical maneuver {cfg.kind}')
        if min(cfg.climb_m_s, cfg.cruise_m_s, cfg.ramp_s, cfg.hold_s, cfg.width_scale, cfg.length_scale) <= 0:
            raise ValueError('Climb, forward speed, durations, and formation scales must be positive')
        narrow, wide = (float(gate[0]) for gate in task.gates)
        if any(gate[1] != 0 for gate in task.gates):
            raise ValueError('Vertical maneuvers use gates centered on y = 0')
        start = float(task.start_x)
        finish = float(task.finish_x) + 1.2
        vx = float(cfg.cruise_m_s)
        # The first few seconds establish the suspended-net equilibrium before full cruise.
        t_ramp = 4.0
        x_ramp = start + vx * t_ramp / 2
        x_brake = finish - vx * 1.5
        t_brake = t_ramp + (x_brake - x_ramp) / vx
        self.end = t_brake + 3.0
        self.x = BPoly.from_derivatives([0, t_ramp, t_brake, self.end],
            [[start, 0, 0], [x_ramp, vx, 0], [x_brake, vx, 0], [finish, 0, 0]])
        self.contract = (0.0, self.time_at_distance(narrow - start - 2.0).item())
        expand_start = self.time_at_distance(narrow - start + cfg.gate_buffer_m).item()
        self.expand = (expand_start, expand_start + 2.8)
        begin = self.time_at_distance(narrow - start + cfg.maneuver_margin_m).item()
        self.gate_distances = [narrow - start, wide - start]
        self.path = SimpleNamespace(length=finish - start, level=5)
        self._build_vertical(cfg, begin, wide - start)
        rng = np.random.default_rng(cfg.seed)
        lateral = cfg.lateral_m * rng.uniform(0.97, 1.03) if cfg.kind == 'combined' else 0.0
        mid = begin + cfg.ramp_s + cfg.hold_s / 2
        y_times = [0, begin - 0.8, mid, mid + 1.6, self.maneuver_times[1], self.end]
        self.y = BPoly.from_derivatives(y_times, [[0, 0, 0], [0, 0, 0], [lateral, 0, 0],
                                                  [0.65 * lateral, 0, 0], [0, 0, 0], [0, 0, 0]])
        self.pose_begin = begin - 1.2
        self.pose_release = self.climb_window[1] + 0.40
        self.pose_end = self.pose_release + 1.5
        self.times = np.unique(np.r_[self.x.x, self.y.x, self.z.x])
        self.waypoints = np.column_stack((self.times, self.sample(self.times)[:, 0]))
        self._check_limits(cfg)

    def _build_vertical(self, cfg, begin, wide_distance):
        vz = float(cfg.climb_m_s)
        ramp, hold = float(cfg.ramp_s), float(cfg.hold_s)
        start_z = float(cfg.height_m)
        times = [0.0, begin]
        states = [[start_z, 0.0, 0.0]] * 2

        def advance(duration, velocity):
            z, previous, _ = states[-1]
            times.append(times[-1] + duration)
            states.append([z + 0.5 * duration * (previous + velocity), velocity, 0.0])

        advance(ramp, vz)
        advance(hold, vz)
        self.climb_window = (begin, times[-1] + ramp)
        advance(ramp, 0.0)
        finish_lift = times[-1]
        self.descent_window = None
        if cfg.kind == 'reversal':
            if cfg.descent_m_s <= 0:
                raise ValueError('Reversal needs a positive descent speed magnitude')
            down = float(cfg.descent_m_s)
            descent_hold = (states[-1][0] - start_z) / down - ramp
            if descent_hold < 0.4:
                raise ValueError('Descent plateau needs at least 0.4 seconds')
            advance(0.25, 0.0)
            down_start = times[-1]
            advance(ramp, -down)
            advance(descent_hold, -down)
            advance(ramp, 0.0)
            self.descent_window = (down_start, times[-1])
        else:
            advance(0.5, 0.0)
            times.append(times[-1] + float(cfg.return_s))
            states.append([start_z, 0.0, 0.0])
        self.maneuver_times = np.array([begin - 1.2, times[-1]])
        if (finish_lift <= begin or times[-1] >= self.time_at_distance(wide_distance - cfg.gate_buffer_m).item()
                or times[-1] >= self.end):
            raise ValueError('Insufficient space between gates for the vertical maneuver')
        times.append(self.end)
        states.append([start_z, 0.0, 0.0])
        self.z = BPoly.from_derivatives(times, states)

    def sample(self, times):
        t = np.clip(np.asarray(times), 0, self.end)
        return np.stack([np.stack([axis(t, d) for axis in (self.x, self.y, self.z)], axis=-1)
                         for d in range(3)], axis=-2)

    def time_at_distance(self, distance):
        d = np.asarray(distance)
        start = self.x(0).item()
        length = self.x(self.end).item() - start
        return np.array([brentq(lambda t: self.x(t) - (start + s), 0.0, self.end)
                         for s in np.clip(d, 0.0, length).flat]).reshape(d.shape)

    def pose_envelope(self, times):
        rise = formation_profile(np.asarray(times), (self.pose_begin, self.climb_window[0] + 0.35),
                                 (self.pose_release, self.pose_end), 0.5)[..., 0]
        return 2 * (1 - rise)

    def attitude(self, times):
        envelope = self.pose_envelope(times)
        angles = np.deg2rad([self.parameters[k] for k in ('roll_deg', 'pitch_deg', 'yaw_deg')])
        return envelope[..., None] * angles

    def formation(self, times, pairs, compressed_scale):
        def offsets(t):
            t = np.asarray(t)
            width = formation_profile(t, self.contract, self.expand, compressed_scale)[..., 0]
            active = self.pose_envelope(t)
            width *= 1 + active * (self.parameters['width_scale'] - 1)
            length = 1 + active * (self.parameters['length_scale'] - 1)
            scales = np.stack((length, width, np.ones_like(width)), axis=-1)
            angles = self.attitude(t)
            matrix = Rotation.from_euler('xyz', angles).as_matrix()
            return np.einsum('tij,taj->tai', matrix, scales[:, None] * pairs)

        dt = 0.001
        before, center, after = offsets(times - dt), offsets(times), offsets(times + dt)
        return np.stack((center, (after - before) / (2 * dt), (after + before - 2 * center) / dt**2), axis=1)

    def _check_limits(self, cfg):
        t = np.linspace(0, self.end, 12001)
        p, v, a = self.sample(t).transpose(1, 0, 2)
        jerk = np.stack([axis(t, 3) for axis in (self.x, self.y, self.z)], axis=-1)
        if p[:, 2].min() < cfg.min_height_m or p[:, 2].max() > cfg.max_height_m:
            raise ValueError(f'Net center height {p[:, 2].min():.2f}–{p[:, 2].max():.2f} m exceeds the prescribed corridor')
        if (np.linalg.norm(a, axis=1).max() > cfg.max_accel_m_s2
                or np.linalg.norm(jerk, axis=1).max() > cfg.max_jerk_m_s3):
            raise ValueError('Reference acceleration or jerk exceeds limit')
        if v[:, 0].min() < -1e-8:
            raise ValueError('Forward reference reversed')
        sustained_windows = [(self.climb_window, cfg.climb_m_s, 1)]
        if self.descent_window is not None:
            sustained_windows.append((self.descent_window, cfg.descent_m_s, -1))
        sustained = {}
        for window, speed, direction in sustained_windows:
            start, end = window
            level = 0.8 * speed

            def above_threshold(time):
                return direction * self.z(time, 1) - level

            first = brentq(above_threshold, start, start + cfg.ramp_s)
            last = brentq(above_threshold, end - cfg.ramp_s, end)
            duration = last - first
            if duration < 0.4:
                raise ValueError('Reference must sustain 80% of the vertical speed target for 0.4 s')
            sustained['climb' if direction > 0 else 'descent'] = duration
        self.audit = {
            'height_range_m': [float(p[:, 2].min()), float(p[:, 2].max())],
            'peak_speed_m_s': float(np.linalg.norm(v, axis=1).max()),
            'minimum_forward_during_maneuver_m_s': float(v[(t >= self.maneuver_times[0]) &
                                                           (t <= self.maneuver_times[1]), 0].min()),
            'peak_climb_m_s': float(v[:, 2].max()),
            'peak_descent_m_s': float(-v[:, 2].min()),
            'reference_time_above_80_percent_s': sustained,
            'peak_acceleration_m_s2': float(np.linalg.norm(a, axis=1).max()),
            'peak_jerk_m_s3': float(np.linalg.norm(jerk, axis=1).max()),
        }

    def check_gate_clearance(self, pairs, compressed_scale, widths, post_radius, post_height, drone_height):
        t = np.linspace(0, self.end, 6001)
        center = self.sample(t)[:, 0]
        offsets = self.formation(t, pairs, compressed_scale)[:, 0]
        deltas = offsets[:, :, None] - offsets[:, None, :]
        pair = np.triu_indices(4, 1)
        self.audit['nominal_min_spacing_m'] = float(np.linalg.norm(deltas[:, pair[0], pair[1]], axis=-1).min())
        if self.audit['nominal_min_spacing_m'] < 0.60:
            raise ValueError('Nominal aircraft separation is below 0.60 m')
        self.audit['nominal_assembly_top_m'] = float((center[:, 2, None] + offsets[:, :, 2]).max() + drone_height + 0.29)
        self.audit['nominal_top_margin_to_8m_m'] = 8.0 - self.audit['nominal_assembly_top_m']
        self.audit['nominal_net_floor_clearance_m'] = float(center[:, 2].min() - 0.2)
        self.audit['maneuver_to_wide_buffer_m'] = float(self.x(0) + self.gate_distances[1]
                                                       - self.x(self.maneuver_times[1]))
        results = []
        for distance, width in zip(self.gate_distances, widths):
            gate_x = self.x(0).item() + distance
            near = abs(center[:, 0] - gate_x) < self.parameters['gate_buffer_m']
            half = np.maximum(abs(offsets[near, :, 1]).max(axis=1) + 0.29, 0.645)
            clearance = float((width / 2 - abs(center[near, 1]) - half).min())
            highest = (center[near, 2, None] + offsets[near, :, 2]).max() + drone_height + 0.29
            if clearance < 0.025 or highest >= post_height or center[near, 2].min() <= 0.2:
                raise ValueError('Nominal assembly envelope does not fit the gate')
            results.append(clearance)
        return results

    def diagnostics(self):
        coefficients = {}
        for name, axis in zip('xyz', (self.x, self.y, self.z)):
            poly = PPoly.from_bernstein_basis(axis)
            coefficients[name] = {'times_s': poly.x.tolist(), 'power_coefficients': poly.c.tolist()}
        return dict(self.audit, generator=self.parameters, total_seconds=self.end,
                    maneuver_time_s=self.maneuver_times.tolist(), climb_window_s=self.climb_window,
                    descent_window_s=self.descent_window, waypoints_time_and_position=self.waypoints.tolist(),
                    key_states=np.concatenate((self.times[:, None], self.sample(self.times).reshape(-1, 9)), axis=1).tolist(),
                    segments=coefficients)
