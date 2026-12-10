"""Seeded layouts, geometric feasibility and known-map planning for the net assembly."""

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, gaussian_filter1d
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import make_interp_spline
from scipy.optimize import minimize

from .spatial_trajectory import SpatialTrajectory


DIFFICULTIES = {
    'low': (3, (3.45, 4.30), 0.9, 5),
    'medium': (4, (2.55, 3.28), 1.35, 7),
    'high': (5, (2.10, 2.59), 1.30, 10),
}
# From the wide–narrow–wide measured swept assembly envelope.
LONG_HALF = 0.92
WIDE_HALF = 0.915
NARROW_HALF = 0.65
MIN_SCALE = 0.55


def free_openings(row, half_width):
    """List free intervals at an obstacle row, accounting for both side boundaries."""
    edges = [(-half_width, -half_width), *sorted((y - r, y + r) for _, y, r, _ in row),
             (half_width, half_width)]
    free = []
    finish = -half_width
    for begin, end in edges:
        if begin > finish:
            free.append((finish, begin))
        finish = max(finish, end)
    return free


def generate_map(task, seed):
    level = task.forest.difficulty
    count, gap_range, amplitude, clutter_count = DIFFICULTIES[level]
    rng = np.random.default_rng(seed)
    half = task.field_size[1] / 2
    rows = []
    side = rng.choice([-1, 1])
    x_grid = np.linspace(task.entry_x + 3, task.exit_x - 3, count)
    for i, x in enumerate(x_grid):
        x = x + rng.uniform(-.32, .32)
        y = side * (-1)**i * rng.uniform(.48, 1.) * amplitude + rng.uniform(-.24, .24)
        opening = rng.uniform(*gap_range)
        trunks = []
        for sign in (-1, 1):
            edge = y + sign * opening / 2
            while True:
                radius = rng.uniform(.27, .49)
                center = edge + sign * radius
                if abs(center) > half - .22:
                    break
                trunks.append([x + rng.uniform(-.32, .32), center, radius, rng.uniform(5.9, 7.1)])
                edge += sign * (2 * radius + rng.uniform(.35, 1.05))
        rows.append({'x_m': float(x), 'cylinders': trunks})
    columns = [c for row in rows for c in row['cylinders']]
    for _ in range(clutter_count):
        for _ in range(40):
            candidate = [rng.uniform(task.entry_x + 1, task.exit_x - 1), rng.uniform(-half + .65, half - .65),
                         rng.uniform(.24, .44), rng.uniform(5.9, 7.1)]
            if abs(candidate[1]) < amplitude + gap_range[1] / 2 + .6:
                continue
            if all(np.hypot(candidate[0] - c[0], candidate[1] - c[1]) > candidate[2] + c[2] + .30 for c in columns):
                columns.append(candidate)
                break
    return {'seed': int(seed), 'difficulty': level, 'entry_x_m': float(task.entry_x), 'exit_x_m': float(task.exit_x),
            'field_size_m': list(task.field_size), 'rows': rows, 'cylinders': columns}


def geometric_corridor(task, layout):
    """Find a monotonic connected corridor with clearance for the compressed assembly."""
    if any(layout[k] != v for k, v in [('entry_x_m', task.entry_x), ('exit_x_m', task.exit_x),
                                       ('field_size_m', list(task.field_size))]):
        raise ValueError('Map boundaries do not match task')
    half = task.field_size[1] / 2
    required = NARROW_HALF + task.forest.clearance_m
    candidates = []
    for row in layout['rows']:
        choices = [(lo, hi) for lo, hi in free_openings(row['cylinders'], half) if hi-lo >= 2*required]
        if not choices:
            return None, 'row_has_no_assembly_width'
        candidates.append(choices)
    # A separate lattice reachability check uses all cylinders and x-inflated assembly bounds.
    columns = np.asarray(layout['cylinders'])
    x = np.linspace(task.start_x, task.finish_x, round((task.finish_x - task.start_x) / .20) + 1)
    y = np.linspace(-half + required, half - required, 101)
    dx = np.maximum(abs(x[:, None] - columns[:, 0]) - LONG_HALF, 0.)
    dy = np.maximum(abs(y[:, None] - columns[:, 1]) - required, 0.)
    blocked = (dx[:, None]**2 + dy[None]**2 < (columns[:, 2] + .04)**2).any(-1)
    center = len(y)//2
    reachable = np.zeros(len(y), dtype=bool)
    reachable[center] = True
    forward_steps = max(1, int((x[1]-x[0]) * 0.9 / (y[1]-y[0])))
    for forbidden in blocked:
        reachable = maximum_filter1d(reachable, 2*forward_steps+1, mode='constant') & ~forbidden
    return (candidates, None) if reachable[center] else (None, 'no_connected_monotonic_corridor')


def corridor_route(task, layout, openings, fraction):
    """Select openings with a minimum lateral motion and clearance cost."""
    xs = [task.start_x, task.entry_x - 1.5, *(r['x_m'] for r in layout['rows']), task.exit_x + 1.8, task.finish_x]
    options = [[0.], [0.]] + [[lo + fraction*(hi-lo) for lo, hi in row] for row in openings] + [[0.], [0.]]
    cost = np.zeros(1)
    parents = []
    for i, (prev, now) in enumerate(zip(options, options[1:])):
        delta = np.subtract.outer(now, prev)
        step = xs[i+1] - xs[i]
        trajectory_cost = cost[None] + (delta/step)**2 + .025*np.asarray(now)[:, None]**2
        trajectory_cost[abs(delta) > 0.85*step] = np.inf
        if not np.isfinite(trajectory_cost).any():
            raise ValueError('No chain of openings satisfies maximum transition slope')
        parents.append(trajectory_cost.argmin(axis=1))
        cost = trajectory_cost.min(axis=1)
    choice = int(cost.argmin())
    ys = [options[-1][choice]]
    for row, parent in zip(reversed(options[:-1]), reversed(parents)):
        choice = int(parent[choice]); ys.append(row[choice])
    return np.column_stack((xs, ys[::-1]))


class ForestPath:
    def __init__(self, task, layout, controls):
        self.controls = controls
        self.start_x, self.finish_x = controls[[0, -1], 0]
        self.height = task.trajectory.height_m
        self.spline = make_interp_spline(controls[:, 0], controls[:, 1], k=5,
                                         bc_type=([(1, 0.), (2, 0.)], [(1, 0.), (2, 0.)]))
        x = np.linspace(self.start_x, self.finish_x, 3701)
        dy = self.spline(x, 1)
        chord_rate = np.hypot(1, dy)
        s = np.r_[0., cumulative_trapezoid(chord_rate, x)]
        self.inverse = make_interp_spline(s, x, k=5, bc_type=([(1, 1.), (2, 0.)], [(1, 1.), (2, 0.)]))
        self.length = float(s[-1])
        self.control_distance = np.interp(controls[:, 0], x, s)
        self.first_straight, self.maneuver_end = np.interp([task.entry_x, task.exit_x], x, s)
        self.min_radius = 1 / max((abs(self.spline(x, 2)) / chord_rate**3).max(), 1e-12)
        if self.min_radius < task.forest.min_turn_radius_m or abs(dy).max() > .85:
            raise ValueError('Smoothed route fails radius or forward slope')
        cylinders = np.asarray(layout['cylinders'])
        dx = np.maximum(abs(x[:, None] - cylinders[:, 0]) - LONG_HALF, 0.)
        radius = cylinders[:, 2] + task.forest.clearance_m
        lateral_demand = np.sqrt(np.maximum(radius**2 - dx**2, 0.))
        available = abs(self.spline(x)[:, None] - cylinders[:, 1]) - lateral_demand
        available[dx >= radius] = np.inf
        available = np.minimum(available.min(1), task.field_size[1] / 2 - abs(self.spline(x)))
        if available.min() < NARROW_HALF:
            raise ValueError('Smoothed route has insufficient compressed clearance')
        target = np.clip((available - NARROW_HALF)/(WIDE_HALF-NARROW_HALF), 0, 1)
        radius_samples = round(task.forest.formation_ramp_m / (x[1]-x[0]))
        transition = gaussian_filter1d(minimum_filter1d(target, 2*radius_samples+1), radius_samples/4)
        scale = MIN_SCALE + (1-MIN_SCALE)*transition
        self.width_spline = make_interp_spline(s, scale, k=3)
        half = NARROW_HALF + (scale-MIN_SCALE)/(1-MIN_SCALE)*(WIDE_HALF-NARROW_HALF)
        if np.any(half > available + 1e-5):
            raise ValueError('Width transition intersects planning envelope')
        self.minimum_corridor_half = float(available.min())

    def sample(self, s):
        x = self.inverse(s)
        dx = self.inverse(s, 1)
        ddx = self.inverse(s, 2)
        dy = self.spline(x, 1)
        return (np.stack((x, self.spline(x), np.full_like(x, self.height)), -1),
                np.stack((dx, dy*dx, np.zeros_like(x)), -1),
                np.stack((ddx, self.spline(x, 2)*dx**2 + dy*ddx, np.zeros_like(x)), -1))


class ForestTrajectory(SpatialTrajectory):
    def __init__(self, path, task):
        self.path = path
        speed = task.forest.speed
        open_override = task.forest.get('open_speed_m_s')
        extension = getattr(path, 'straight_extension_m', 0.)
        count = 31 + int(np.ceil(extension / 1.25))
        self.speed_knots = np.unique(np.r_[np.linspace(0, path.length, count), path.first_straight, path.maneuver_end])
        s = np.linspace(0, path.length, max(5001, int(np.ceil(path.length / .01)) + 1))
        _, tangent, derivative = path.sample(s)
        curvature = abs(np.cross(tangent, derivative)[:, 2]) / np.linalg.norm(tangent, axis=1)**3
        scale = float(task.forest.speed_scale)
        minimum_scale = getattr(path, 'minimum_scale', MIN_SCALE)
        if speed == 'conservative':
            cap, narrow = 1.18 * scale, 1.00 * scale
        elif speed == 'fast':
            cap, narrow = 2.40 * scale, 1.74 * scale
        else:
            raise ValueError(f'Unknown speed profile {speed}')
        restricted_override = task.forest.get('restricted_speed_m_s')
        if open_override is not None:
            cap = float(open_override)
        if restricted_override is not None:
            narrow = float(restricted_override)
        if not 0 < narrow <= cap:
            raise ValueError('Restricted speed must be positive and at most the open speed')
        forest_cap = task.forest.get('forest_speed_m_s')
        forest_margin = task.forest.get('forest_speed_margin_m', 0.)
        if forest_margin < 0 or (forest_cap is not None and not narrow <= forest_cap <= cap):
            raise ValueError('Forest speed must be between the restricted and open speeds, with nonnegative margin')
        target = np.full_like(self.speed_knots, cap)
        for i, (a, b) in enumerate(zip(self.speed_knots[:-1], self.speed_knots[1:])):
            mask = (s >= a-0.012) & (s <= b+0.012)
            width = float(path.width_spline(s[mask]).min())
            turn = np.sqrt(task.forest.lateral_accel_m_s2 / max(curvature[mask].max(), 1e-8))
            if open_override is not None:
                gap_limit = cap if width >= .999 else narrow
            else:
                gap_limit = narrow + (cap-narrow)*np.clip((width-minimum_scale)/(1-minimum_scale), 0, 1)
            if forest_cap is not None and a <= path.maneuver_end + forest_margin and b >= path.first_straight - forest_margin:
                gap_limit = min(gap_limit, forest_cap)
            target[i:i+2] = np.minimum(target[i:i+2], min(gap_limit, turn))
        target[[0,-1]] = 0.0
        accel = task.forest.tangential_accel_m_s2 / 1.875
        for start, stop, direction in ((1, len(target), 1), (len(target)-2, -1, -1)):
            for i in range(start, stop, direction):
                k = i-direction
                target[i] = min(target[i], np.sqrt(target[k]**2+2*accel*abs(self.speed_knots[i]-self.speed_knots[k])))
        self.knot_velocities = target
        self._set_times()
        # Keep the assembly at its start for a brief settling interval.
        self.times = np.r_[0., 2.8+self.time_knots[1:]]
        self.travel_end = self.time_knots[-1]+2.8
        self.times = np.r_[self.times, self.travel_end+0.6]
        self.entry_exit_times = self.time_at_distance([path.first_straight, path.maneuver_end])+2.8

    def sample(self, times):
        return super().sample(np.asarray(times)-2.8)

    def width(self, time):
        s, _, _ = self.timing(np.asarray(time)-2.8)
        return np.clip(self.path.width_spline(s), MIN_SCALE, 1.)

    def offsets(self, times, points):
        def offset(t):
            scale = self.width(t)
            return points[None] * np.stack((np.ones_like(scale), scale, np.ones_like(scale)), -1)[:, None]
        dt = .001
        middle = offset(times)
        first, last = offset(times-dt), offset(times+dt)
        return np.stack((middle,(last-first)/(2*dt),(last+first-2*middle)/dt**2), axis=1)

    def diagnostics(self):
        return {'control_points_m': self.path.controls.tolist(), 'speed_knot_distance_m': self.speed_knots.tolist(),
                'speed_knot_time_s': (self.time_knots+2.8).tolist(), 'speed_knot_m_s': self.knot_velocities.tolist(),
                'entry_exit_reference_s': self.entry_exit_times.tolist(), 'arc_length_m': self.path.length,
                'total_reference_s': float(self.times[-1]), 'minimum_turn_radius_m': self.path.min_radius,
                'minimum_corridor_half_m': self.path.minimum_corridor_half,
                'minimum_width_scale': float(self.width(np.linspace(0, self.times[-1], 2500)).min())}


def plan_route(task, layout, openings):
    failures = []
    for fraction in (.50, .46, .54, .42, .58, .38, .62):
        try:
            controls = corridor_route(task, layout, openings, fraction)
            return ForestPath(task, layout, controls), None
        except ValueError as error:
            failures.append(str(error))
    # Refine individual passage centres when a single offset fraction cannot
    # clear adjacent cylinders after smoothing.
    try:
        controls = corridor_route(task, layout, openings, .50)
    except ValueError:
        return None, '; '.join(dict.fromkeys(failures))
    xs = controls[:, 0]
    guess = controls[2:-2, 1]
    bounds = [next((lo + NARROW_HALF, hi - NARROW_HALF) for lo, hi in row if lo < y < hi)
              for row, y in zip(openings, guess)]
    basis = make_interp_spline(xs, np.eye(len(xs))[:, 2:-2], k=5,
                               bc_type=([(1, np.zeros(len(guess))), (2, np.zeros(len(guess)))],
                                        [(1, np.zeros(len(guess))), (2, np.zeros(len(guess)))]))
    grid = np.linspace(xs[0], xs[-1], 420)
    matrix, first, second = (basis(grid, order) for order in range(3))
    obstacles = np.asarray(layout['cylinders'])
    dx = np.maximum(abs(grid[:, None] - obstacles[:, 0]) - LONG_HALF, 0.)
    radius = obstacles[:, 2] + task.forest.clearance_m
    at_x, at_obstacle = np.where(dx < radius)
    sign = np.sign((matrix @ guess)[at_x] - obstacles[at_obstacle, 1])
    goal = obstacles[at_obstacle, 1]*sign + np.sqrt(radius[at_obstacle]**2 - dx[at_x, at_obstacle]**2) + NARROW_HALF + .016
    rows = matrix[at_x]*sign[:, None]

    def loss(y):
        return np.mean((second @ y)**2) + .015*np.mean((y-guess)**2)

    def limits(y):
        dy = first @ y
        curvature = abs(second @ y) / (1+dy**2)**1.5
        return np.r_[rows @ y-goal, .83-abs(dy), 1/task.forest.min_turn_radius_m-curvature]

    result = minimize(loss, guess, method='SLSQP', bounds=bounds, constraints={'type': 'ineq', 'fun': limits},
                      options={'maxiter': 90, 'ftol': 1e-8})
    if result.success:
        controls[2:-2, 1] = result.x
        try:
            return ForestPath(task, layout, controls), None
        except ValueError as error:
            failures.append(str(error))
    else:
        failures.append('Independent passage refinement could not meet constraints')
    return None, '; '.join(dict.fromkeys(failures))


def describe_layout(task, layout):
    rows = layout['rows']
    widths = [max((hi-lo for lo,hi in free_openings(row['cylinders'], task.field_size[1]/2)), default=0.)
              for row in rows]
    count = len(layout['cylinders'])
    return {'cylinder_count': count, 'cylinders_per_100_m2': 100*count/((task.exit_x-task.entry_x)*task.field_size[1]),
            'row_max_openings_m': widths, 'row_count': len(rows)}
