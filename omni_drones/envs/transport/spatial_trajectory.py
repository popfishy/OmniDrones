"""Gate-aligned spatial paths with independent time and formation profiles."""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import make_interp_spline
from scipy.spatial.transform import Rotation

from .timed_trajectory import formation_profile


PRESETS = {
    "crest": (1, (0.0, 0.78, -0.12, 0.24, 0.0), 0.0, 0.0),
    "valley": (1, (0.0, -0.49, 0.55, 0.12, 0.0), 0.0, 0.0),
    "s_left": (2, (0.0, 0.62, 0.30, -0.28, 0.0), 1.25, 0.0),
    "s_right": (2, (0.0, -0.24, 0.73, 0.20, 0.0), -1.30, 0.0),
    "reversals": (3, (0.0, 0.67, 0.10, 0.72, -0.35, 0.0), 2.35, 7.0),
    "dive_recovery": (3, (0.0, 1.05, 1.26, -0.45, -0.20, 0.0), -1.65, 9.0),
    "helix": (4, (), 1.0, 18.0),
    "figure_eight": (4, (), 1.0, 20.0),
}
TIME_PROFILES = {
    "pulse": (0.0, 0.82, 1.0, 0.58, 0.96, 0.78, 0.0),
    "late_surge": (0.0, 0.96, 0.67, 0.90, 0.63, 1.0, 0.0),
}
SPEED_KNOTS = np.array([0, 0.14, 0.28, 0.48, 0.65, 0.90, 1.0])


def smoothstep(u):
    u = np.clip(u, 0, 1)
    return u**3 * (10 + u * (-15 + 6 * u))


class GatePath:
    def __init__(self, start_x, finish_x, gates, margin, recovery_margin, kind, seed, height, amplitude):
        self.start_x = start_x
        self.finish_x = finish_x
        (narrow_x, narrow_y), (wide_x, wide_y) = gates
        self.entry = np.array([narrow_x + margin, narrow_y, height])
        self.exit = np.array([wide_x - recovery_margin, wide_y, height])
        span = self.exit[0] - self.entry[0]
        if span <= 0 or amplitude <= 0 or not start_x < narrow_x < wide_x < finish_x:
            raise ValueError("Gates must leave room for the aligned straights and maneuver")
        self.level, heights, sideways, self.bank_degrees = PRESETS[kind]
        rng = np.random.default_rng(seed)
        variation = rng.uniform(0.95, 1.05, 2) * amplitude
        if self.level < 4:
            f = np.linspace(0, 1, len(heights))
            pattern = [0, 1, -1, 0.8, -0.65, 0] if len(f) == 6 else [0, 1, 0, -1, 0]
            self.controls = np.stack((
                self.entry[0] + f * span,
                narrow_y + (wide_y - narrow_y) * f + np.asarray(pattern) * sideways * variation[0],
                height + np.asarray(heights) * variation[1],
            ), axis=-1)
        else:
            self.controls = self._loops(kind, height, variation, span)
        chord = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.controls, axis=0), axis=1))]
        direction = np.array([1.0, 0.0, 0.0])
        boundary = [(1, direction), (2, np.zeros(3))]
        self.spline = make_interp_spline(chord, self.controls, k=5, bc_type=(boundary, boundary))
        u = np.linspace(0, chord[-1], max(2500, int(chord[-1] * 120)))
        arc_rate = np.linalg.norm(self.spline(u, 1), axis=1)
        distance = np.r_[0.0, cumulative_trapezoid(arc_rate, u)]
        # Fit C² inverse with exact endpoint derivatives, including zero curvature.
        inverse_boundary = [(1, 1.0), (2, 0.0)]
        self.inverse_arc = make_interp_spline(distance, u, k=5, bc_type=(inverse_boundary, inverse_boundary))
        self.first_straight = self.entry[0] - start_x
        self.maneuver_end = self.first_straight + distance[-1]
        self.length = self.maneuver_end + finish_x - self.exit[0]
        self.control_distance = np.r_[0.0, self.first_straight + np.interp(chord, u, distance), self.length]

    def _loops(self, kind, height, variation, span):
        if span < 22:
            raise ValueError("Looping maneuvers need a 22 m open area between aligned straights")
        cx, cy, _ = (self.entry + self.exit) / 2
        if kind == "helix":
            angle = np.linspace(0, 2 * np.pi, 17)
            rx, ry = np.array([4.5, 4.0]) * variation[0]
            loop = np.stack((cx + rx * np.sin(angle), cy - ry * np.cos(angle),
                             height + 0.15 + np.linspace(0, 1.45 * variation[1], len(angle))), axis=-1)
            before = [[cx - rx - 3.1, cy - ry * 0.22, height], [cx - rx, cy - ry * 0.87, height + 0.1]]
            after = [[cx + rx, cy - ry * 0.85, loop[-1, 2]], [cx + rx + 3.1, cy - ry * 0.24, height + 0.65]]
        else:
            angle = np.linspace(-np.pi / 2, 3 * np.pi / 2, 17)
            rx, ry = np.array([5.8, 3.9]) * variation[0]
            loop = np.stack((cx + rx * np.sin(angle), cy + ry * np.sin(2 * angle),
                             height + 0.60 + 0.55 * variation[1] * (1 + np.cos(angle)) / 2), axis=-1)
            before = [[cx - rx - 3.1, cy + 1.9, height + 0.25]]
            after = [[cx - rx + 2.1, cy - 4.2, height + 0.37], [cx + rx + 2.0, cy - 2.2, height + 0.2]]
        return np.vstack((self.entry, before, loop, after, self.exit))

    def sample(self, distance):
        s = np.asarray(distance, dtype=float)
        inside = (s > self.first_straight) & (s < self.maneuver_end)
        local = np.clip(s, self.first_straight, self.maneuver_end) - self.first_straight
        u = self.inverse_arc(local)
        rate = self.inverse_arc(local, 1)[..., None]
        slope = self.spline(u, 1)
        p = self.spline(u)
        v = slope * rate
        a = self.spline(u, 2) * rate**2 + slope * self.inverse_arc(local, 2)[..., None]
        anchor = np.where((s < self.first_straight)[..., None], self.entry, self.exit)
        edge = np.where(s < self.first_straight, self.first_straight, self.maneuver_end)
        axis = np.array([1.0, 0.0, 0.0])
        return (np.where(inside[..., None], p, anchor + (s - edge)[..., None] * axis),
                np.where(inside[..., None], v, axis), np.where(inside[..., None], a, 0.0))


class SpatialTrajectory:
    def __init__(self, path, parameters, gates):
        self.path = path
        self.parameters = dict(parameters)
        self.parameters['height_range_m'] = list(parameters['height_range_m'])
        speed_cap = float(parameters['speed_m_s'])
        limits = [parameters[key] for key in ('tangential_accel_m_s2', 'lateral_accel_m_s2', 'vertical_speed_m_s', 'min_radius_m')]
        if min(speed_cap, *limits) <= 0:
            raise ValueError('Trajectory limits must be positive')
        spatial = np.linspace(0, path.length, max(5001, int(path.length * 200)))
        p, v, a = path.sample(spatial)
        curvature = np.linalg.norm(np.cross(v, a), axis=1) / np.linalg.norm(v, axis=1)**3
        self.min_radius = 1.0 / max(curvature.max(), 1e-12)
        if self.min_radius < parameters['min_radius_m']:
            raise ValueError(f"Spatial radius {self.min_radius:.2f} m is below {parameters['min_radius_m']:.2f} m")
        altitude = parameters['height_range_m']
        if p[:, 2].min() < altitude[0] or p[:, 2].max() > altitude[1]:
            raise ValueError(f'Reference height {p[:, 2].min():.2f}–{p[:, 2].max():.2f} m is outside {altitude}')
        buffer = parameters['gate_buffer_m']
        inside = (spatial >= path.first_straight) & (spatial <= path.maneuver_end)
        if p[inside, 0].min() <= gates[0][0] + buffer or p[inside, 0].max() >= gates[1][0] - buffer:
            raise ValueError('The generated maneuver intrudes into a gate alignment zone')
        fractions = np.unique(np.r_[SPEED_KNOTS, np.arange(1, 16) / 16]) if path.level >= 3 else SPEED_KNOTS
        self.speed_knots = fractions * path.length
        requested = np.interp(fractions, SPEED_KNOTS, TIME_PROFILES[parameters['timing']]) * speed_cap
        if path.level >= 3:
            # Cap both ends of each interval. The smooth speed blend stays between them.
            for index, (lower, upper) in enumerate(zip(self.speed_knots[:-1], self.speed_knots[1:])):
                mask = (spatial >= lower) & (spatial <= upper)
                turn_cap = np.sqrt(parameters['lateral_accel_m_s2'] / max(curvature[mask].max(), 1e-12))
                climb_cap = parameters['vertical_speed_m_s'] / max(abs(v[mask, 2]).max(), 1e-12)
                requested[index:index + 2] = np.minimum(requested[index:index + 2], min(turn_cap, climb_cap))
            # Adjacent time knots need enough distance for a quintic speed ramp.
            accel = parameters['tangential_accel_m_s2'] / 1.875
            for i in range(1, len(requested)):
                requested[i] = min(requested[i], np.sqrt(requested[i - 1]**2 + 2 * accel * (self.speed_knots[i] - self.speed_knots[i - 1])))
            for i in range(len(requested) - 2, -1, -1):
                requested[i] = min(requested[i], np.sqrt(requested[i + 1]**2 + 2 * accel * (self.speed_knots[i + 1] - self.speed_knots[i])))
        self.knot_velocities = requested
        self._set_times()
        _, vel, acc = self.sample(np.linspace(0, self.time_knots[-1], 6001)).transpose(1, 0, 2)
        speed = np.linalg.norm(vel, axis=1)
        along, normal = self.acceleration_components(vel, acc)
        self.speed_reduction = min(
            1.0, speed_cap / speed.max(), parameters['vertical_speed_m_s'] / max(abs(vel[:, 2]).max(), 1e-12),
            np.sqrt(parameters['tangential_accel_m_s2'] / max(abs(along).max(), 1e-12)),
            np.sqrt(parameters['lateral_accel_m_s2'] / max(normal.max(), 1e-12)),
        )
        if self.speed_reduction < 0.999999:
            self.knot_velocities *= self.speed_reduction * 0.998
            self._set_times()
        self.times = self.time_at_distance(path.control_distance)
        self.waypoints = np.column_stack((self.times, path.sample(path.control_distance)[0]))
        self.maneuver_times = self.time_at_distance([path.first_straight, path.maneuver_end])
        narrow_distance = gates[0][0] - path.start_x
        through = self.time_at_distance([narrow_distance - buffer, narrow_distance + buffer])
        expansion_end = self.time_at_distance(narrow_distance + buffer + 3.4).item()
        self.contract = (0.0, through[0])
        self.expand = (through[1], expansion_end)
        self.bank_degrees = path.bank_degrees if parameters['bank_deg'] is None else parameters['bank_deg']
        self.gate_distances = [narrow_distance, path.length - (path.finish_x - gates[1][0])]

    @staticmethod
    def acceleration_components(velocity, acceleration):
        speed = np.linalg.norm(velocity, axis=-1).clip(min=1e-8)
        direction = velocity / speed[..., None]
        along = (direction * acceleration).sum(-1)
        normal = np.linalg.norm(acceleration - along[..., None] * direction, axis=-1)
        return along, normal

    def _set_times(self):
        duration = 2 * np.diff(self.speed_knots) / (self.knot_velocities[1:] + self.knot_velocities[:-1])
        self.time_knots = np.r_[0.0, np.cumsum(duration)]

    def timing(self, times):
        t = np.clip(np.asarray(times), 0, self.time_knots[-1])
        segment = np.searchsorted(self.time_knots[1:-1], t)
        duration = np.diff(self.time_knots)[segment]
        u = (t - self.time_knots[segment]) / duration
        before = self.knot_velocities[segment]
        delta = self.knot_velocities[segment + 1] - before
        distance = self.speed_knots[segment] + duration * (before * u + delta * u**4 * (2.5 - 3*u + u**2))
        return distance, before + delta * smoothstep(u), delta * 30 * u**2 * (1-u)**2 / duration

    def time_at_distance(self, distance):
        distance = np.asarray(distance, dtype=float)
        low, high = np.zeros_like(distance), np.full_like(distance, self.time_knots[-1])
        for _ in range(48):
            middle = (high + low) / 2
            early = self.timing(middle)[0] < distance
            low, high = np.where(early, middle, low), np.where(early, high, middle)
        return np.where(distance <= 0, 0.0, np.where(distance >= self.path.length, self.time_knots[-1], (low + high) / 2))

    def sample(self, times):
        s, rate, accel = self.timing(times)
        p, v, a = self.path.sample(s)
        return np.stack((p, v * rate[..., None], a * rate[..., None]**2 + v * accel[..., None]), axis=-2)

    def attitude(self, times):
        s, _, _ = self.timing(times)
        _, tangent, derivative = self.path.sample(s)
        yaw = np.arctan2(tangent[..., 1], tangent[..., 0])
        alpha = (s - self.path.first_straight) / (self.path.maneuver_end - self.path.first_straight)
        turn_envelope = smoothstep(alpha / 0.12) * smoothstep((1 - alpha) / 0.12)
        bank = np.deg2rad(self.bank_degrees)
        lateral = np.cross(tangent, derivative)[..., 2]
        roll = bank * np.tanh(7 * lateral) * turn_envelope
        pitch = 0.35 * bank * np.tanh(3 * tangent[..., 2]) * turn_envelope
        if self.path.level < 3:
            yaw = np.zeros_like(yaw)
        return np.stack((roll, pitch, yaw), axis=-1)

    def formation(self, times, pairs, compressed_scale):
        def offsets(t):
            width = formation_profile(t, self.contract, self.expand, compressed_scale)[..., 0]
            angles = self.attitude(t)
            matrix = Rotation.from_euler('xyz', angles.reshape(-1, 3)).as_matrix()
            scale = np.stack((np.ones_like(width), width, np.ones_like(width)), axis=-1)
            return np.einsum('tij,taj->tai', matrix, scale[..., None, :] * pairs)

        times = np.asarray(times)
        epsilon = 0.001
        before, middle, after = offsets(times - epsilon), offsets(times), offsets(times + epsilon)
        return np.stack((middle, (after - before) / (2 * epsilon), (after + before - 2 * middle) / epsilon**2), axis=1)

    def diagnostics(self):
        times = np.linspace(0, self.times[-1], 10001)
        p, v, a = self.sample(times).transpose(1, 0, 2)
        tangential, normal = self.acceleration_components(v, a)
        heading = self.attitude(times)
        return {
            'generator': self.parameters, 'difficulty': self.path.level,
            'waypoints_time_and_position': self.waypoints.tolist(),
            'spatial_spline': {'knots': self.path.spline.t.tolist(), 'coefficients': self.path.spline.c.tolist(),
                               'degree': self.path.spline.k},
            'arc_length_m': self.path.length, 'total_seconds': self.times[-1],
            'maneuver_time_s': self.maneuver_times.tolist(), 'speed_knot_time_s': self.time_knots.tolist(),
            'speed_knot_distance_m': self.speed_knots.tolist(), 'speed_knot_m_s': self.knot_velocities.tolist(),
            'gate_reference_times_s': self.time_at_distance(self.gate_distances).tolist(),
            'formation_contract_time_s': self.contract, 'formation_expand_time_s': self.expand,
            'height_range_m': [float(p[:, 2].min()), float(p[:, 2].max())],
            'peak_speed_m_s': float(np.linalg.norm(v, axis=1).max()),
            'peak_vertical_speed_m_s': float(abs(v[:, 2]).max()),
            'peak_tangential_accel_m_s2': float(abs(tangential).max()),
            'peak_normal_accel_m_s2': float(normal.max()), 'min_radius_m': self.min_radius,
            'peak_requested_roll_deg': float(np.rad2deg(abs(heading[:, 0]).max())),
        }

    def check_gate_clearance(self, pairs, compressed_scale, widths, post_radius, post_height, drone_height):
        """Check nominal rotor, projected tether, and undeformed net envelopes near each gate."""
        times = np.linspace(0, self.times[-1], 6001)
        centers = self.sample(times)[:, 0]
        drones = centers[:, None, :] + self.formation(times, pairs, compressed_scale)[:, 0]
        drones[..., 2] += drone_height
        offsets = np.array([[-0.625, -0.625], [-0.625, 0.625], [0.625, -0.625], [0.625, 0.625]])
        net = centers[:, None, :] + np.pad(offsets[None], ((0, 0), (0, 0), (0, 1)))
        components = np.concatenate((drones, net), axis=1)
        radius = np.array([0.29] * 4 + [0.02] * 4)
        half_width = (abs(components[..., 1] - centers[:, 1, None]) + radius).max(axis=1)
        net_floor = (components[..., 2] - radius).min(axis=1)
        drone_ceiling = (components[..., 2] + radius).max(axis=1)
        gate_x = [self.path.start_x + self.gate_distances[0], self.path.exit[0] + self.parameters['recovery_margin_m']]
        result = []
        for x, width in zip(gate_x, widths):
            near = abs(centers[:, 0] - x) <= (abs(components[..., 0] - centers[:, 0, None]) + radius).max(1) + post_radius
            clearance = float(width / 2 - half_width[near].max())
            if clearance <= 0 or net_floor[near].min() <= 0 or drone_ceiling[near].max() >= post_height:
                raise ValueError(f'Estimated assembly envelope does not fit gate x={x:.2f} m')
            result.append(clearance)
        return result


def build_trajectory(task):
    parameters = task.trajectory.generated
    if not 0 < parameters['gate_buffer_m'] < min(parameters['maneuver_margin_m'], parameters['recovery_margin_m']):
        raise ValueError('The gate buffer must be positive and shorter than the maneuver margin')
    path = GatePath(task.start_x, task.finish_x + 1.4, task.gates, parameters['maneuver_margin_m'], parameters['recovery_margin_m'],
                    parameters['kind'], parameters['seed'], parameters['height_m'], parameters['amplitude'])
    return SpatialTrajectory(path, parameters, task.gates)
