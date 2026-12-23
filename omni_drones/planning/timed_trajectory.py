"""Time-parameterized translation and formation references for net transport."""

import numpy as np
from scipy.interpolate import CubicSpline


class TimedTrajectory:
    def __init__(self, waypoints, initial_velocity, final_velocity):
        self.waypoints = np.asarray(waypoints, dtype=np.float64)
        if (
            self.waypoints.ndim != 2
            or self.waypoints.shape[1] != 4
            or len(self.waypoints) < 2
            or not np.isfinite(self.waypoints).all()
        ):
            raise ValueError("Waypoints must be finite rows of [time, x, y, z]")
        self.times = self.waypoints[:, 0]
        if self.times[0] != 0 or np.any(np.diff(self.times) <= 0):
            raise ValueError("Waypoint times must start at zero and strictly increase")
        self.spline = CubicSpline(
            self.times, self.waypoints[:, 1:],
            bc_type=((1, np.asarray(initial_velocity)), (1, np.asarray(final_velocity))),
        )

    def sample(self, times):
        times = np.asarray(times).clip(self.times[0], self.times[-1])
        return np.stack([self.spline(times, derivative) for derivative in range(3)], axis=-2)

    def diagnostics(self, interval=0.002):
        # Compare the left polynomial at its upper endpoint with the right
        # polynomial at local time zero, without finite differencing the join.
        a, b, c, d = self.spline.c[:, :-1]
        h = np.diff(self.times)[:-1, None]
        left = np.stack((((a * h + b) * h + c) * h + d, (3 * a * h + 2 * b) * h + c,
                         6 * a * h + 2 * b))
        right = self.spline.c[[3, 2, 1], 1:].copy()
        right[2] *= 2
        continuity = np.max(np.abs(left - right), axis=(1, 2), initial=0)
        duration = self.times[-1]
        samples = np.linspace(0, duration, int(np.ceil(duration / interval)) + 1)
        position, velocity, acceleration = self.sample(samples).transpose(1, 0, 2)
        interval_indices = np.searchsorted(self.times[1:-1], samples)
        start, end = self.waypoints[interval_indices], self.waypoints[interval_indices + 1]
        alpha = ((samples - start[:, 0]) / (end[:, 0] - start[:, 0]))[:, None]
        linear_position = start[:, 1:] + alpha * (end[:, 1:] - start[:, 1:])
        return {
            "waypoints_time_and_position": self.waypoints.tolist(),
            "power_basis_descending_in_seconds_from_segment_start": self.spline.c.tolist(),
            "maximum_join_discontinuity_position_velocity_acceleration": continuity.tolist(),
            "waypoint_max_error_m": float(np.abs(self.spline(self.times) - self.waypoints[:, 1:]).max()),
            "maximum_deviation_from_waypoint_chords_m": float(
                np.linalg.norm(position - linear_position, axis=-1).max()
            ),
            "sample_interval_s": float(samples[1] - samples[0]),
            "position_min_xyz_m": position.min(0).tolist(),
            "position_max_xyz_m": position.max(0).tolist(),
            "minimum_forward_reference_m_s": float(velocity[:, 0].min()),
            "peak_speed_m_s": float(np.linalg.norm(velocity, axis=-1).max()),
            "peak_acceleration_m_s2": float(np.linalg.norm(acceleration, axis=-1).max()),
        }


def formation_profile(times, contract, expand, compressed_scale):
    """Return width scale and the first two derivatives of its time schedule."""
    if not 0 <= contract[0] < contract[1] <= expand[0] < expand[1]:
        raise ValueError("Contraction must precede expansion, with positive durations")
    if not 0 < compressed_scale <= 1:
        raise ValueError("Compressed scale must be in (0, 1]")

    def transition(bounds):
        duration = bounds[1] - bounds[0]
        u = np.clip((times - bounds[0]) / duration, 0, 1)
        return np.stack(
            (
                u**3 * (10 + u * (-15 + 6 * u)),
                30 * u**2 * (1 - u)**2 / duration,
                60 * u * (1 - u) * (1 - 2 * u) / duration**2,
            ),
            axis=-1,
        )

    profile = (1 - compressed_scale) * (transition(expand) - transition(contract))
    profile[..., 0] += 1
    return profile
