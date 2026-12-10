"""Plan through a seeded two-dimensional cylinder field at fixed formation heading."""

from itertools import combinations

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BSpline, make_interp_spline
from scipy.ndimage import label
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial import Delaunay

from .forest_course import ForestTrajectory
from .spatial_trajectory import smoothstep


def generate_map(task, seed):
    rng = np.random.default_rng(seed)
    level = task.forest.difficulty
    count = {'low': 24, 'medium': 31, 'high': 37}[level]
    half = task.field_size[1] / 2
    # Sample everywhere and reject a proposed tree if it severs compressed
    # forward connectivity. Reachability is recomputed over the entire field,
    # so no obstacle-free centerline is chosen or protected during sampling.
    x_grid, y_grid = grid(task, 0.20)
    y_grid = np.linspace(-half, half, 2*len(y_grid)-1)
    p = task.random_forest
    required = p.planning_margin_m+0.020
    mask = np.broadcast_to(half-abs(y_grid)-p.compressed_half_width_m >= required,
                           (len(x_grid), len(y_grid))).copy()
    columns = []
    rejected = dict(tree_overlap=0, compressed_connectivity=0)
    middle_bit = 1 << (len(y_grid)//2)
    if level == 'medium':
        # An inhomogeneous point process puts more trees into two random groves.
        # Grove centres, orientation and all tree locations are still sampled.
        grove_x = np.array([task.entry_x+4.7, task.exit_x-4.7])+rng.uniform(-0.65, 0.65, 2)
        grove_tilt = rng.uniform(-0.15, 0.15, 2)
    for _ in range(12 * count):
        y = rng.uniform(-half + 0.35, half - 0.35)
        if level == 'medium' and rng.random() < 0.97:
            grove = rng.integers(2)
            x = grove_x[grove]+grove_tilt[grove]*y+rng.normal(0., 0.94)
            if not task.entry_x+2.2 < x < task.exit_x-2.2:
                continue
        else:
            x = rng.uniform(task.entry_x + 2.2, task.exit_x - 2.2)
        radius = rng.uniform(0.39, 0.68)
        if any((x-a)**2 + (y-b)**2 < (radius+r+0.12)**2 for a, b, r, _ in columns):
            rejected['tree_overlap'] += 1
            continue
        candidate = (x, y, radius, 6.)
        xs, ys, clearance = compressed_patch(task, x_grid, y_grid, candidate)
        saved = mask[xs, ys].copy()
        mask[xs, ys] &= clearance >= required
        reachable = middle_bit
        for strip in np.packbits(mask, axis=1, bitorder='little'):
            reachable = (reachable | reachable << 1 | reachable >> 1) & int.from_bytes(strip, 'little')
            if not reachable:
                break
        if not reachable & middle_bit:
            mask[xs, ys] = saved
            rejected['compressed_connectivity'] += 1
            continue
        columns.append([x, y, radius, rng.uniform(5.85, 6.8)])
        if len(columns) == count:
            break
    return dict(seed=int(seed), difficulty=level, cylinders=columns, rejected_tree_draws=rejected,
                field_size_m=list(task.field_size), entry_x_m=float(task.entry_x), exit_x_m=float(task.exit_x))


def grid(task, resolution):
    half = task.field_size[1] / 2
    x = np.linspace(task.start_x, task.finish_x, round((task.finish_x-task.start_x)/resolution)+1)
    y = np.linspace(-half, half, round(2*half/resolution)+1)
    return x, y


def box_clearance(x, y, columns, longitudinal, half_width, boundary):
    """Distance of a complete commanded-pose envelope to the closest cylinder or wall."""
    rear, front = longitudinal
    delta_x = columns[:, 0] - np.asarray(x)[..., None]
    dx = np.maximum(np.maximum(rear-delta_x, delta_x-front), 0.)
    dy = np.maximum(abs(np.asarray(y)[..., None]-columns[:, 1])-np.asarray(half_width)[..., None], 0.)
    return np.minimum((np.hypot(dx, dy)-columns[:, 2]).min(axis=-1), boundary-abs(y)-half_width)


def compressed_patch(task, x, y, column):
    cx, cy, radius, _ = column
    p = task.random_forest
    half = p.compressed_half_width_m
    rear, front = p.longitudinal_box_m
    reach = radius + p.planning_margin_m + 0.50
    xs = slice(np.searchsorted(x, cx-front-reach), np.searchsorted(x, cx-rear+reach, side='right'))
    ys = slice(np.searchsorted(y, cy-half-reach), np.searchsorted(y, cy+half+reach, side='right'))
    dx = np.maximum(np.maximum(x[xs]+rear-cx, cx-x[xs]-front), 0.)
    dy = np.maximum(abs(y[ys]-cy)-half, 0.)
    return xs, ys, np.hypot(dx[:, None], dy[None, :])-radius


def open_compressed_grid(task, columns, x, y):
    half = task.random_forest.compressed_half_width_m
    clearance = np.broadcast_to(task.field_size[1]/2-abs(y)-half, (len(x), len(y))).copy()
    for column in columns:
        xs, ys, distances = compressed_patch(task, x, y, column)
        clearance[xs, ys] = np.minimum(clearance[xs, ys], distances)
    return clearance


def expanded_blocked(task, columns, x, y):
    """Cells entirely covered by a wall or a guaranteed interior airframe disc.

    Any continuous expanded path projects to an eight-connected chain of unblocked
    cells. A blocked cell must be entirely in collision, including its corners.
    The disc core accounts for measured spread in airframe positions relative to
    their centroid. This centroid is free to move in both planar dimensions.
    """
    p = task.random_forest
    rx, ry = (x[1]-x[0])/2, (y[1]-y[0])/2
    offset, core = p.expanded_core_offset_m, p.expanded_core_radius_m
    wall = task.field_size[1]/2 - offset - core
    blocked = np.broadcast_to(abs(y)-ry > wall, (len(x), len(y))).copy()
    for cx, cy, radius, _ in columns:
        reach = radius+core
        for a, b in ((offset, offset), (-offset, offset), (offset, -offset), (-offset, -offset)):
            ox, oy = cx-a, cy-b
            xs = slice(np.searchsorted(x, ox-reach), np.searchsorted(x, ox+reach, side='right'))
            ys = slice(np.searchsorted(y, oy-reach), np.searchsorted(y, oy+reach, side='right'))
            d2 = (abs(x[xs]-ox)+rx)**2
            e2 = (abs(y[ys]-oy)+ry)**2
            blocked[xs, ys] |= d2[:, None] + e2[None, :] < reach**2
    return blocked


def spans_sides(blocked):
    regions, _ = label(blocked)
    low = np.unique(regions[:, 0])
    high = np.unique(regions[:, -1])
    return bool(np.intersect1d(low[low != 0], high[high != 0], assume_unique=True).size)


def barrier_slabs(blocked, x):
    """Disjoint transverse barriers certified by four-connected occupied cells."""
    slabs = []
    begin = 0
    while spans_sides(blocked[begin:]):
        lo, hi = begin, len(x)-1
        while hi > lo:
            end = (lo+hi)//2
            if spans_sides(blocked[begin:end+1]):
                hi = end
            else:
                lo = end+1
        end = hi
        lo, hi = begin, end
        while hi > lo:
            mid = (lo+hi+1)//2
            if spans_sides(blocked[mid:end+1]):
                lo = mid
            else:
                hi = mid-1
        dx = (x[1]-x[0])/2
        slabs.append((float(x[lo]-dx), float(x[end]+dx)))
        begin = end+1
        if begin == len(x):
            break
    combined = []
    for left, right in slabs:
        if combined and left-combined[-1][1] < 1.15:
            combined[-1] = (combined[-1][0], right)
        else:
            combined.append((left, right))
    return combined


def lattice_route(clearance, x, y, margin, max_slope=0.85):
    """Use a monotonic compressed lattice path to seed continuous optimization."""
    shift = max(1, int(max_slope*(x[1]-x[0])/(y[1]-y[0])+1e-8))
    # Prefer clear paths, short lateral travel and remaining within the field interior.
    last = np.full(len(y), np.inf)
    middle = abs(y).argmin()
    last[middle] = 0.
    parents = []
    moves = np.arange(-shift, shift+1)
    targets = np.arange(len(y))
    sources = targets[None, :] - moves[:, None]
    valid = (sources >= 0) & (sources < len(y))
    sources = sources.clip(0, len(y)-1)
    for strip in clearance[1:]:
        scores = last[sources] + 0.14*moves[:, None]**2
        scores[~valid] = np.inf
        parent = sources[scores.argmin(axis=0), targets]
        last = scores.min(axis=0) + 0.02 * y**2 + 0.032 / np.maximum(strip, 0.01)
        last[strip < margin] = np.inf
        if not np.isfinite(last).any():
            return None
        parents.append(parent)
    if not np.isfinite(last[middle]):
        return None
    indices = [middle]
    for parent in reversed(parents):
        indices.append(parent[indices[-1]])
    return y[indices[::-1]]


def width_schedule(task, x, available):
    """Set a C² conservative transition before and after intervals that lack width."""
    p = task.random_forest
    tight = available < p.expanded_half_width_m + 0.005
    indices = np.flatnonzero(tight)
    if not indices.size:
        return np.ones_like(x), []
    separation = 2*p.minimum_transition_m + 1.1
    chunks = np.split(indices, np.flatnonzero(np.diff(x[indices]) > separation)+1)
    scale = np.ones_like(x)
    segments = []
    for chunk in chunks:
        enter, leave = x[chunk[0]]-0.36, x[chunk[-1]]+0.36
        ramp = p.minimum_transition_m
        if enter-ramp < x[0] or leave+ramp > x[-1]:
            raise ValueError('insufficient approach or post-forest recovery space')
        down = smoothstep((x-enter+ramp)/ramp)
        up = smoothstep((x-leave)/ramp)
        scale -= (1-p.compressed_scale)*(down-up)
        segments.append(dict(enter_x_m=float(enter), leave_x_m=float(leave),
                             recover_by_x_m=float(leave+ramp+0.34)))
    return scale, segments


class RandomForestPath:
    def __init__(self, task, layout, spline, controls):
        self.spline = spline
        self.controls = controls
        self.start_x, self.finish_x = task.start_x, task.finish_x
        self.height = task.trajectory.height_m
        p = task.random_forest
        count = max(3701, int(np.ceil((self.finish_x-self.start_x)*100))+1)
        x = np.linspace(self.start_x, self.finish_x, count)
        y, slope = self.spline(x), self.spline(x, 1)
        rate = np.hypot(1., slope)
        s = np.r_[0., cumulative_trapezoid(rate, x)]
        boundary = ([(1, 1.), (2, 0.)], [(1, 1.), (2, 0.)])
        self.inverse = make_interp_spline(s, x, k=5, bc_type=boundary)
        self.length = float(s[-1])
        self.first_straight, self.maneuver_end = np.interp([task.entry_x, task.exit_x], x, s)
        self.min_radius = float(1/max(np.max(abs(self.spline(x, 2))/rate**3), 1e-12))
        if abs(slope).max() > 0.85 or self.min_radius < task.forest.min_turn_radius_m:
            raise ValueError('smoothed path violates slope or turn radius limit')
        self.maximum_slope = float(abs(slope).max())
        columns = np.asarray(layout['cylinders'])
        rear, front = p.longitudinal_box_m
        dx = np.maximum(np.maximum(x[:, None]+rear-columns[:, 0], columns[:, 0]-x[:, None]-front), 0.)
        radius = columns[:, 2]+p.planning_margin_m+0.009
        demand = np.sqrt(np.maximum(radius**2-dx**2, 0.))
        space = np.where(dx < radius, abs(y[:, None]-columns[:, 1])-demand, np.inf)
        available = np.minimum(space.min(axis=1), task.field_size[1]/2-abs(y)-p.planning_margin_m-0.009)
        self.minimum_corridor_half = float(available.min())
        if available.min() < p.compressed_half_width_m:
            raise ValueError('smoothed path lacks compressed clearance')
        scale, self.segments = width_schedule(task, x, available)
        self.width_spline = make_interp_spline(s, scale, k=3)
        self.minimum_scale = float(p.compressed_scale)
        fractions = (scale-p.compressed_scale)/(1-p.compressed_scale)
        half = p.compressed_half_width_m + fractions*(p.expanded_half_width_m-p.compressed_half_width_m)
        clearance = box_clearance(x, y, columns, p.longitudinal_box_m, half, task.field_size[1]/2)
        # Clearance is 1-Lipschitz in the swept translation and half-width. The
        # extra sample margin bounds motion between the 1 cm validation stations.
        if clearance.min() < p.planning_margin_m+0.008:
            raise ValueError('width ramp invades continuous clearance bound')
        self.planning_clearance = float(clearance.min()-0.008)

    def sample(self, s):
        x = self.inverse(s)
        dx, ddx = self.inverse(s, 1), self.inverse(s, 2)
        y, dy, ddy = (self.spline(x, order) for order in range(3))
        zeros = np.zeros_like(x)
        return (np.stack((x, y, zeros+self.height), -1), np.stack((dx, dy*dx, zeros), -1),
                np.stack((ddx, ddy*dx**2+dy*ddx, zeros), -1))


def smooth_route(task, layout, x, seed_y):
    """Fit a fixed-heading quintic with footprint-aware inequalities."""
    p = task.random_forest
    stations = np.linspace(x[0], x[-1], round((x[-1]-x[0])/1.15)+1)
    knots = np.r_[[x[0]]*6, stations[1:-1], [x[-1]]*6]
    count = len(knots)-6
    basis = BSpline(knots, np.eye(count)[:, 3:-3], 5)
    samples = np.linspace(x[0], x[-1], 371)
    values, slopes, curves = (basis(samples, i) for i in range(3))
    target = np.interp(samples, x, seed_y)
    columns = np.asarray(layout['cylinders'])
    rear, front = p.longitudinal_box_m
    radius = columns[:, 2]+p.planning_margin_m+0.023
    dx = np.maximum(np.maximum(samples[:, None]+rear-columns[:, 0], columns[:, 0]-samples[:, None]-front), 0.)
    at, obstacle = np.where(dx < radius)
    sign = np.where(target[at] >= columns[obstacle, 1], 1., -1.)
    clearance = np.sqrt(radius[obstacle]**2-dx[at, obstacle]**2)+p.compressed_half_width_m
    plane = values[at] * sign[:, None]
    floor = columns[obstacle, 1]*sign + clearance
    cap = task.field_size[1]/2 - p.compressed_half_width_m-p.planning_margin_m-0.023
    matrix = np.vstack((plane, values, slopes, curves))
    constraints = LinearConstraint(matrix, np.r_[floor, np.full(len(samples), -cap),
                                                 np.full(len(samples), -0.80), np.full(len(samples), -0.39)],
                                   np.r_[np.full(len(at), np.inf), np.full(len(samples), cap),
                                         np.full(len(samples), 0.80), np.full(len(samples), 0.39)])
    hessian = (values.T@values + 5.0*(curves.T@curves))/len(samples)
    linear = values.T@target/len(samples)
    guess = np.linalg.lstsq(values, target, rcond=None)[0]
    result = minimize(lambda z: (0.5*z@hessian@z-linear@z, hessian@z-linear), guess,
                      jac=True, method='SLSQP', constraints=[constraints], options={'maxiter': 55, 'ftol': 1e-8})
    if not result.success:
        raise ValueError('constrained continuous smoothing failed')
    spline = BSpline(knots, np.r_[np.zeros(3), result.x, np.zeros(3)], 5)
    return RandomForestPath(task, layout, spline, np.column_stack((stations, spline(stations))))


def classify_pairs(task, columns):
    centers = columns[:, :2]
    edges = sorted(set(tuple(sorted(edge)) for tri in Delaunay(centers).simplices for edge in combinations(tri, 2)))
    p = task.random_forest
    rows = []
    for a, b in edges:
        direction = centers[b]-centers[a]
        length = np.linalg.norm(direction)
        unit = direction/length
        gap = length-columns[a, 2]-columns[b, 2]
        middle = centers[a] + (columns[a, 2]+gap/2)*unit
        third = np.hypot(*(centers-middle).T)-columns[:, 2]
        third[[a, b]] = np.inf
        limit = max(gap/2, 0.0)
        if third.min() < limit:
            kind = 'obstructed_by_third_column'
        elif gap < 2*(p.compressed_half_width_m+p.planning_margin_m):
            kind = 'blocked_pair'
        elif gap < 2*(p.expanded_core_offset_m+p.expanded_core_radius_m):
            kind = 'candidate_compression_gap'
        else:
            kind = 'wider_pair'
        rows.append(dict(a=int(a), b=int(b), surface_gap_m=float(gap), classification=kind,
                         midpoint_x_m=float(middle[0]), midpoint_y_m=float(middle[1])))
    return rows


def bottleneck_widths(task, columns, path, slabs):
    """Effective transverse widths including fore/aft overlap and sidewalls."""
    rear, front = task.random_forest.longitudinal_box_m
    boundary = task.field_size[1]/2
    widths = []
    for left, right in slabs:
        x = np.linspace(left, right, max(101, int((right-left)*100)+1))[:, None]
        y = path.spline(x)
        dx = np.maximum(np.maximum(x+rear-columns[:, 0], columns[:, 0]-x-front), 0.)
        reaches = dx < columns[:, 2]
        extent = np.sqrt(np.maximum(columns[:, 2]**2-dx**2, 0.))
        lower = np.where(reaches & (columns[:, 1] < y), columns[:, 1]+extent, -np.inf)
        upper = np.where(reaches & (columns[:, 1] >= y), columns[:, 1]-extent, np.inf)
        gap = np.minimum(upper.min(1), boundary) - np.maximum(lower.max(1), -boundary)
        widths.append(float(gap.min()))
    return widths


def screen_map(task, layout):
    columns = np.asarray(layout['cylinders'])
    p = task.random_forest
    spacing = p.raster_spacing_m
    x, y = grid(task, spacing)
    clearance = open_compressed_grid(task, columns, x, y)
    coarse, _ = label(clearance >= p.planning_margin_m, structure=np.ones((3, 3)))
    if coarse[0, len(y)//2] == 0 or coarse[0, len(y)//2] != coarse[-1, len(y)//2]:
        return None, 'compressed_grid_disconnected'
    blocked = expanded_blocked(task, columns, x, y)
    slabs = barrier_slabs(blocked, x)
    if not slabs:
        finer_x, finer_y = grid(task, spacing/2)
        finer = expanded_blocked(task, columns, finer_x, finer_y)
        slabs = barrier_slabs(finer, finer_x)
        spacing /= 2
    if not slabs:
        return None, 'expanded_disconnection_unproved'
    # Refine laterally for route slopes, keeping the longitudinal grid.
    y = np.linspace(y[0], y[-1], 4*len(y)-3)
    clearance = open_compressed_grid(task, columns, x, y)
    seed = lattice_route(clearance, x, y, p.planning_margin_m + 0.020)
    if seed is None:
        return None, 'no_forward_compressed_route'
    try:
        path = smooth_route(task, layout, x, seed)
    except ValueError as error:
        return None, str(error)
    segments = path.segments
    if not segments:
        return None, 'no_required_width_transition'
    if segments[-1]['recover_by_x_m'] > task.finish_x:
        return None, 'insufficient_terminal_recovery'
    widths = bottleneck_widths(task, columns, path, slabs)
    width_min = 2*(p.compressed_half_width_m+p.planning_margin_m)
    width_max = 2*(p.expanded_core_offset_m+p.expanded_core_radius_m)
    if any(not width_min <= width <= width_max for width in widths):
        return None, 'effective_bottleneck_width_out_of_range'
    for segment in segments:
        overlaps = [i for i, (left, right) in enumerate(slabs)
                    if left < segment['leave_x_m'] and right > segment['enter_x_m']]
        segment['barrier_indices'] = overlaps
    certified = sum(bool(r['barrier_indices']) for r in segments)
    high = any(len(r['barrier_indices']) >= 2 or (
        r['barrier_indices'] and r['leave_x_m']-r['enter_x_m'] >= 5.5 and
        np.ptp(np.arctan(path.spline(np.linspace(r['enter_x_m'], r['leave_x_m'], 60), 1))) >= 0.23
    ) for r in segments)
    if layout['difficulty'] == 'low' and (certified != 1 or high):
        return None, 'low_bottleneck_count'
    if layout['difficulty'] == 'medium' and certified < 2:
        return None, 'medium_lacks_separated_bottlenecks'
    if layout['difficulty'] == 'high' and not high:
        return None, 'high_lacks_continuous_or_turning_bottleneck'
    layout.update(barriers_m=slabs, barrier_min_cross_section_m=widths, certificate_spacing_m=spacing,
                  route_knots=path.spline.t.tolist(), route_coefficients=path.spline.c.tolist(),
                  route_controls=path.controls.tolist(), narrow_sections=segments, adjacent_pairs=classify_pairs(task, columns))
    return path, None


def restore_path(task, layout):
    spline = BSpline(layout['route_knots'], layout['route_coefficients'], 5)
    controls = np.asarray(layout['route_controls'])
    low, high = controls[[0, -1], 0]
    if task.start_x > low or task.finish_x < high:
        raise ValueError('Run-up study can extend, but cannot crop, the frozen route')
    if task.start_x < low or task.finish_x > high:
        if np.max(np.abs([spline([low, high], i) for i in (0, 1, 2)])) > 1e-8:
            raise ValueError('Frozen path cannot join the straight extensions continuously')

        def extended(x, order=0):
            return np.where((x < low) | (x > high), 0., spline(np.clip(x, low, high), order))

        if task.start_x < low:
            controls = np.vstack(([task.start_x, 0.], controls))
        if task.finish_x > high:
            controls = np.vstack((controls, [task.finish_x, 0.]))
        path = RandomForestPath(task, layout, extended, controls)
        path.straight_extension_m = (low - task.start_x) + (task.finish_x - high)
        return path
    return RandomForestPath(task, layout, spline, controls)


class RandomForestTrajectory(ForestTrajectory):
    def __init__(self, path, task, formation_mode='adaptive'):
        self.formation_mode = formation_mode
        super().__init__(path, task)

    def width(self, t):
        return self.width_derivatives(t)[0]

    def width_derivatives(self, t):
        s, v, a = self.timing(np.asarray(t)-2.8)
        if self.formation_mode != 'adaptive':
            constant = 1. if self.formation_mode == 'expanded' else self.path.minimum_scale
            return s*0.+constant, s*0., s*0.
        profile = self.path.width_spline(s)
        d1, d2 = self.path.width_spline(s, 1), self.path.width_spline(s, 2)
        return np.clip(profile, self.path.minimum_scale, 1.), d1*v, d2*v**2+d1*a

    def offsets(self, times, points):
        value, speed, acceleration = self.width_derivatives(times)
        p = np.broadcast_to(points, (len(value), *points.shape)).copy()
        p[:, :, 1] *= value[:, None]
        v, a = np.zeros_like(p), np.zeros_like(p)
        v[:, :, 1] = speed[:, None]*points[:, 1]
        a[:, :, 1] = acceleration[:, None]*points[:, 1]
        return np.stack((p, v, a), axis=1)
