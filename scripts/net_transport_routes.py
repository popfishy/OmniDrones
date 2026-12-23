"""Smooth planar bends and time windows for loaded tracking tests."""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BPoly


LEVELS = ((2., 2.), (3., 3.5), (3.5, 4.9), (3.8, 6.458), (4.2, 8.443))
START = 8.8
OPEN_FIELD_M = (70., 60.)
OPEN_CEILING_M = 12.
OPEN_CLEARANCE_M = 5.


def smooth(value):
    unit = np.clip(value, 0., 1.)
    return unit**3 * (10. - 15. * unit + 6. * unit**2), 30. * unit**2 * (1 - unit)**2


def bend(start, kind, level, sign, seconds, transition=.24, entry_hold=.35, plateau=.56, speed_margin=1., ramp_time=0.):
    speed, normal = LEVELS[level]
    speed *= speed_margin
    ramp = ramp_time or (2.7 if level >= 2 else 2.3)
    curve_start = ramp + entry_hold
    curve_length = 2 * transition + plateau
    starts = [curve_start] if kind == 'turn' else [curve_start, curve_start + curve_length + .12]
    brake = starts[-1] + curve_length + (.16 if kind == 'turn' else .42)
    brake_ramp = (2.1 if level >= 2 else 1.9) if kind == 'turn' else ramp
    finish = brake + brake_ramp
    time = np.linspace(0., finish, int(np.ceil(finish * 2000)) + 1)
    rise, rise_gradient = smooth(time / ramp)
    fall, fall_gradient = smooth((time - brake) / brake_ramp)
    speeds = speed * (rise - fall)
    accelerations = speed * (rise_gradient / ramp - fall_gradient / brake_ramp)
    curvatures = np.zeros_like(time)
    for index, arrival in enumerate(starts):
        enter, _ = smooth((time - arrival) / transition)
        leave, _ = smooth((time - arrival - transition - plateau) / transition)
        curvatures += ((-1)**index * sign * normal / speed**2) * (enter - leave)
    angles = cumulative_trapezoid(curvatures * speeds, time, initial=0.)
    tangents = np.column_stack((np.cos(angles), np.sin(angles)))
    velocity = tangents * speeds[:, None]
    coordinates = cumulative_trapezoid(velocity, time, axis=0, initial=0.) + start[:2]
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    acceleration = tangents * accelerations[:, None] + normals * (speeds**2 * curvatures)[:, None]
    spline = BPoly.from_derivatives(time, np.stack((coordinates, velocity, acceleration), axis=1))
    elapsed = (seconds - START).clip(0., finish)
    table = np.zeros((len(seconds), 3, 3))
    climb, climb_gradient = smooth(elapsed / finish)
    table[:, 0, 2] = start[2] + (3.65 - start[2]) * climb
    table[:, 1, 2] = (3.65 - start[2]) * climb_gradient / finish
    unit = elapsed / finish
    table[:, 2, 2] = (3.65 - start[2]) * 60 * unit * (1 - unit) * (1 - 2 * unit) / finish**2
    for order in range(3):
        table[:, order, :2] = spline(elapsed, nu=order)
    window_center = transition + plateau / 2
    windows = [(START + arrival + window_center - .28, START + arrival + window_center + .28) for arrival in starts]
    return table, START + finish, windows


def audit(table, field, ceiling, formation, drone_offset, mass, gravity, max_thrust, radius, connection_limit,
          net_mass, rope_mass, period=.008, height_adjustment=None, minimum_clearance=0., reference_offset=None):
    points = table[:, 0]
    carriers = points[:, None] + formation
    carriers[..., 2] += drone_offset
    if reference_offset is not None:
        carriers += reference_offset[:, 0, None]
    footprint = np.concatenate((points[:, None], carriers), axis=1)
    clearance = np.min(np.asarray(field) / 2 - np.abs(footprint[..., :2])) - radius
    if height_adjustment is not None:
        carriers[..., 2] += height_adjustment[:, 0]
    headroom = ceiling - max(points[:, 2].max(), carriers[..., 2].max()) - radius
    ceiling_force = max_thrust * .85
    acceleration = np.linalg.norm(table[:, 2] + gravity, axis=1)
    carrier_acceleration = np.broadcast_to(table[:, 2, None, :] + gravity, carriers.shape).copy()
    if height_adjustment is not None:
        carrier_acceleration[..., 2] += height_adjustment[:, 2]
    if reference_offset is not None:
        carrier_acceleration += np.clip(reference_offset[:, 2, None], -2., 2.)
    force = (mass + rope_mass + (net_mass + .25) / 4) * np.linalg.norm(carrier_acceleration, axis=-1).max()
    distances = np.linalg.norm(formation[:, None] - formation[None, :], axis=-1)
    spacing = distances[np.triu_indices(len(formation), k=1)].min()
    net_corner_force = (net_mass + .25) * acceleration.max() / 4
    if (min(clearance, headroom) <= minimum_clearance or force >= ceiling_force
            or spacing < .60 or net_corner_force >= connection_limit):
        raise ValueError(f'Route margins: side {clearance:.3f} m, ceiling {headroom:.3f} m, spacing {spacing:.3f} m, '
                         f'thrust {force:.3f}/{ceiling_force:.3f} N, nominal corner {net_corner_force:.3f}/{connection_limit:.3f} N, '
                         f'minimum side and ceiling margin {minimum_clearance:.3f} m')
    jerk = np.linalg.norm(np.diff(table[:, 2], axis=0) / period, axis=1).max(initial=0.)
    return dict(clearance_m=float(clearance), ceiling_margin_m=float(headroom), thrust_n=float(force),
                tendon_thrust_margin_n=float(ceiling_force - force),
                min_formation_spacing_m=float(spacing), nominal_corner_force_n=float(net_corner_force),
                jerk_m_s3=float(jerk),
                speed_m_s=float(np.linalg.norm(table[:, 1], axis=1).max()),
                acceleration_m_s2=float(np.linalg.norm(table[:, 2], axis=1).max()))
