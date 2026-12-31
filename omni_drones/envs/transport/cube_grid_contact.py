"""Penalty contact between finite net segments and a rigid oriented cube."""

import torch


def _signed_distance(points, half):
    excess = points.abs() - half
    return excess.clamp_min(0).norm(dim=-1) + excess.amax(dim=-1).clamp_max(0)


def closest_segment_box(first, second, half):
    limits = half.unsqueeze(-2) if torch.is_tensor(half) else half
    span = second - first
    divisor = torch.where(span == 0, 1., span)
    face_times = ((torch.stack((-half - first, half - first), dim=-2)) / divisor[..., None, :])
    face_times = torch.where(span[..., None, :] == 0, 0., face_times).flatten(-2)
    ends = torch.zeros_like(face_times[..., :1])
    knots = torch.cat((ends, face_times.clamp(0., 1.), 1. + ends), dim=-1).sort(dim=-1).values
    lower, upper = knots[..., :-1], knots[..., 1:]
    midpoint = first[..., None, :] + span[..., None, :] * ((lower + upper) / 2)[..., None]
    outside = midpoint.abs() > limits
    origin = (first[..., None, :] - midpoint.sign() * limits) * outside
    slope = span[..., None, :] * outside
    stationary = -(origin * slope).sum(dim=-1) / slope.square().sum(dim=-1).clamp_min(1e-20)
    stationary = stationary.clamp(min=lower, max=upper)
    center = first[..., None, :] + span[..., None, :] * stationary[..., None]
    outside_distance = _signed_distance(center, limits).clamp_min(0)

    lower_inside = torch.where(span == 0, 0., face_times.reshape(*span.shape[:-1], 2, 3).amin(dim=-2)).amax(dim=-1).clamp_min(0.)
    upper_inside = torch.where(span == 0, 1., face_times.reshape(*span.shape[:-1], 2, 3).amax(dim=-2)).amin(dim=-1).clamp_max(1.)
    intersects = (lower_inside <= upper_inside) & ((span != 0) | (first.abs() <= half)).all(dim=-1)
    axes_first = (0, 0, 1)
    axes_second = (1, 2, 2)
    initial = first[..., axes_first]
    other = first[..., axes_second]
    rate = span[..., axes_first]
    other_rate = span[..., axes_second]
    numerator = torch.cat((other - initial, -other - initial), dim=-1)
    denominator = torch.cat((rate - other_rate, rate + other_rate), dim=-1)
    if torch.is_tensor(half):
        difference = half[..., axes_first] - half[..., axes_second]
        shift = torch.cat((difference, difference), dim=-1)
        numerator = torch.cat((numerator + shift, numerator - shift, -first), dim=-1)
        denominator = torch.cat((denominator, denominator, span), dim=-1)
    switches = numerator / torch.where(denominator == 0., 1., denominator)
    inside_candidates = torch.cat((lower_inside[..., None], upper_inside[..., None], switches), dim=-1)
    inside_candidates = inside_candidates.clamp(min=lower_inside[..., None], max=upper_inside.maximum(lower_inside)[..., None])
    inside_points = first[..., None, :] + span[..., None, :] * inside_candidates[..., None]
    inside_distance = (inside_points.abs() - limits).amax(dim=-1)
    inside_ties = inside_distance <= inside_distance.amin(dim=-1, keepdim=True) + 1e-7
    inside_fraction = ((inside_candidates.masked_fill(~inside_ties, 1.).amin(dim=-1) +
                        inside_candidates.masked_fill(~inside_ties, 0.).amax(dim=-1)) / 2)
    smallest = outside_distance.amin(dim=-1, keepdim=True)
    ties = outside_distance <= smallest + 1e-7
    outside_fraction = ((stationary.masked_fill(~ties, 1.).amin(dim=-1) +
                         stationary.masked_fill(~ties, 0.).amax(dim=-1)) / 2)
    fraction = torch.where(intersects, inside_fraction, outside_fraction)
    point = first + span * fraction[..., None]
    nearest = point.clamp(-half, half)
    difference = point - nearest
    distance = difference.norm(dim=-1, keepdim=True)
    excess = point.abs() - half
    closest_faces = excess >= excess.amax(dim=-1, keepdim=True) - 1e-7
    axis = closest_faces.to(torch.int32).argmax(dim=-1, keepdim=True)
    facing = 1. - 2. * (point.gather(-1, axis) < 0.).to(point.dtype)
    face = torch.zeros_like(point).scatter_(-1, axis, facing)
    normal = torch.where(distance > 0., difference / distance.clamp_min(1e-12), face)
    signed_distance = _signed_distance(point, half)
    return fraction, normal, signed_distance


CONTACT_MERGE_SIGMA = .006
CONTACT_ACTIVATION_DEPTH = .0015


def face_patch(first, span, half, fraction, normal, depth):
    axis = normal.abs().argmax(-1, keepdim=True)
    lateral = torch.ones_like(first, dtype=torch.bool).scatter_(-1, axis, False)
    parallel = span.abs() < 1.e-12
    safe = torch.where(parallel, 1., span)
    lower, upper = (-half-first)/safe, (half-first)/safe
    begin = torch.where(lateral & ~parallel, torch.minimum(lower, upper), 0.).amax(-1).clamp_min(0.)
    end = torch.where(lateral & ~parallel, torch.maximum(lower, upper), 1.).amin(-1).clamp_max(1.)
    width = (end-begin).clamp_min(0.)
    spread = width * span.gather(-1, axis).squeeze(-1).abs()
    scale = depth.clamp(1.e-9, CONTACT_ACTIVATION_DEPTH)
    flat = (1.-spread/scale).clamp(0.,1.)
    flat *= flat*(3.-2.*flat)
    aligned = ((normal.abs().amax(-1)-.99)/.01).clamp(0.,1.)
    valid = (width>0.) & (depth>0.) & ~(parallel & lateral & (first.abs()>half)).any(-1)
    return torch.where(valid, fraction.lerp(.5*(begin+end), flat*aligned), fraction)


def closest_box_exact(first, second, half):
    half = torch.as_tensor(half, dtype=first.dtype, device=first.device).expand_as(first)
    span = second - first
    span = torch.where(span.abs() < 1.e-14, 0., span)
    safe = torch.where(span == 0., 1., span)
    ends = torch.zeros_like(first[..., :1])
    knots = torch.cat((ends, 1. + ends, (-half-first)/safe, (half-first)/safe), -1).clamp(0., 1.).sort(-1).values
    lo, hi = knots[..., :-1], knots[..., 1:]
    pm = first[..., None, :] + span[..., None, :] * ((.5 * (lo + hi))[..., None])
    sgn = torch.where(pm > 0., 1., -1.).to(first.dtype)
    limits = half.unsqueeze(-2)
    is_out = (pm.abs() > limits).to(first.dtype)
    offset = (first[..., None, :] - sgn * limits) * is_out
    slope = span[..., None, :] * is_out
    denom = slope.square().sum(-1)
    t_opt = torch.where(denom > 1e-20,
                        (-(offset * slope).sum(-1) / denom.clamp_min(1e-20)).clamp(lo, hi), lo)
    left, right = (0, 0, 1), (1, 2, 2)
    shift = half[..., left] - half[..., right]
    diff = first[..., right] - first[..., left]
    total = -first[..., right] - first[..., left]
    delta = span[..., left] - span[..., right]
    summed = span[..., left] + span[..., right]
    numerator = torch.cat((diff+shift, total+shift, diff-shift, total-shift, -first), -1)
    denominator = torch.cat((delta, summed, delta, summed, span), -1)
    switches = numerator / torch.where(denominator.abs() < 1e-20, 1., denominator)
    cands = torch.cat((knots, t_opt, switches.clamp(0., 1.)), -1)
    points = first[..., None, :] + span[..., None, :] * cands[..., None]
    excess = points.abs() - limits
    sd = excess.clamp_min(0.).norm(dim=-1) + excess.amax(-1).clamp_max(0.)
    best = sd.argmin(dim=-1, keepdim=True)
    fraction = cands.gather(-1, best).squeeze(-1)
    point = first + span * fraction[..., None]
    nearest = point.clamp(-half, half)
    difference = point - nearest
    distance = difference.norm(dim=-1, keepdim=True)
    excess = point.abs() - half
    axis = (excess >= excess.amax(-1, keepdim=True) - 1e-7).to(torch.int64).argmax(-1, keepdim=True)
    one = torch.ones_like(point[..., :1])
    face = torch.zeros_like(point).scatter(-1, axis, torch.where(point.gather(-1, axis) < 0., -one, one))
    normal = torch.where(distance > 1e-12, difference / distance.clamp_min(1e-12), face)
    return fraction, normal, excess.clamp_min(0.).norm(dim=-1) + excess.amax(-1).clamp_max(0.)


def sphere_distance(first, second, radius):
    span = second - first
    fraction = (-(span * first).sum(-1) / span.square().sum(-1).clamp_min(1e-20)).clamp(0., 1.)
    radial = first.lerp(second, fraction[..., None])
    length = radial.norm(dim=-1)
    return fraction, -radial / length[..., None].clamp_min(1e-12), length - radius


def cube_grid_contact(center, rotation, velocity, omega, nodes, node_velocity, edges,
                      half, rope_radius, stiffness, damping, friction, max_force, entry_normal=None, spheres=None,
                      shared_nodes=False, contact_model='legacy', diagnostics=None, impulse=None):
    first, second = (nodes[:, edges] - center[:, None, None]).unbind(2)
    if contact_model == 'smooth':
        local_first, local_second = first @ rotation, second @ rotation
        fraction, local_normal, distance = closest_box_exact(local_first, local_second, half)
        fraction = torch.where(distance>=0.,face_patch(local_first,local_second-local_first,half,fraction,
                                                      local_normal,rope_radius-distance),fraction)
    else:
        fraction, local_normal, distance = closest_segment_box(first @ rotation, second @ rotation, half)
    if entry_normal is not None:
        tangent_contact = (distance >= 0.) & (distance < rope_radius)
        retained = (distance < 0.) & entry_normal.any(dim=-1)
        local_normal = torch.where(retained[..., None], entry_normal, local_normal)
        entry_normal.copy_(torch.where((tangent_contact | retained | (distance < 0.))[..., None], local_normal, 0.))
    normal = -local_normal @ rotation.transpose(-1, -2)
    if spheres is not None:
        radial_fraction, radial_normal, radial_distance = sphere_distance(first, second, half[..., 0])
        fraction = torch.where(spheres, radial_fraction, fraction)
        normal = torch.where(spheres[..., None], radial_normal, normal)
        distance = torch.where(spheres, radial_distance, distance)
        if entry_normal is not None:
            entry_normal.masked_fill_(spheres[..., None], 0.)
    arm = first.lerp(second, fraction[..., None])
    speed_first, speed_second = node_velocity[:, edges].unbind(2)
    slip = speed_first.lerp(speed_second, fraction[..., None]) - velocity[:, None] - torch.linalg.cross(omega[:, None], arm)
    approach = (slip * normal).sum(dim=-1)
    depth = (rope_radius - distance).clamp_min(0)
    magnitude = (stiffness * depth + damping * approach).clamp(0., max_force) * (depth > 0.)
    tangent = slip - approach[..., None] * normal
    direction = normal + friction * tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(.12)
    activation = (depth > 0.).to(depth.dtype)
    weight = activation
    if contact_model == 'smooth':
        phase = (depth / CONTACT_ACTIVATION_DEPTH).clamp(0., 1.)
        activation = phase * phase * (3. - 2. * phase)
        magnitude = (stiffness * depth + damping * activation * approach).clamp(0., max_force)
        pairwise = (arm[:, :, None] - arm[:, None, :]).square().sum(-1)
        kernel = torch.exp(-pairwise / (2. * CONTACT_MERGE_SIGMA**2))
        weight = activation / (kernel * activation[:, None, :]).sum(-1).clamp_min(1.)
        magnitude = magnitude * weight
        if impulse is not None:
            dt, inverse_nodes, inverse_mass, inverse_inertia = impulse
            speed = tangent.norm(dim=-1)
            unit = tangent/speed[...,None].clamp_min(1.e-9)
            lever = torch.linalg.cross(arm,unit) @ rotation
            mobility = (1.-fraction).square()*inverse_nodes[:,0]+fraction.square()*inverse_nodes[:,1]
            mobility += inverse_mass[:,None]+(lever.square()*inverse_inertia[:,None]).sum(-1)
            drag = friction*magnitude[...,None]/speed[...,None].clamp_min(.12)
            bounded = torch.minimum(drag,(dt*mobility[...,None]).reciprocal())
            direction = normal+tangent*bounded/magnitude[...,None].clamp_min(1.e-12)
    elif shared_nodes:
        endpoint = ((fraction <= 1e-6) | (fraction >= 1.-1e-6)) & (depth > 0.)
        index = torch.where(fraction < .5, edges[:,0], edges[:,1])
        counts = torch.zeros_like(nodes[...,0]).scatter_add_(1,index,endpoint.to(depth.dtype))
        magnitude = magnitude / torch.where(endpoint,counts.gather(1,index),1.)
    force = magnitude[..., None] * direction
    if diagnostics is not None:
        normal_force = magnitude[..., None] * normal
        diagnostics.append(torch.cat((normal, normal_force, force-normal_force, center[:,None]+arm,
                                      slip, torch.stack((fraction, depth, activation, weight), -1)), -1))
    reaction = torch.zeros_like(nodes)
    reaction.index_add_(1, edges[:, 0], -force * (1 - fraction[..., None]))
    reaction.index_add_(1, edges[:, 1], -force * fraction[..., None])
    active = (magnitude > 0.) & (activation > 1e-3)
    upward = ((normal[..., 2] > .2) & (arm[..., 2] < 0.) & active).any(dim=1)
    return force.sum(1), torch.linalg.cross(arm, force).sum(1), reaction, depth.amax(1), upward


def payload_inertia(case):
    dimensions = case['dimensions']
    shape = case['shape']
    mass = case['mass_kg']
    if (shape not in ('cube', 'box', 'sphere') or len(dimensions) != 3 or min(dimensions) <= 0.
            or mass <= 0. or (shape != 'box' and max(dimensions) != min(dimensions))):
        raise ValueError('Invalid solid payload')
    if shape == 'sphere':
        return (mass * dimensions[0]**2 / 10.,) * 3
    squares = [side**2 for side in dimensions]
    return tuple(mass * (sum(squares) - square) / 12. for square in squares)


def payload_extent(rotation, half, spheres):
    return torch.where(spheres, half[:, 0], (rotation.abs() * half).sum(-1))


def carrier_clearance(local, half, spheres):
    boxes = (local.abs() - half).clamp_min(0.).norm(dim=-1)
    return torch.where(spheres, local.norm(dim=-1) - half[..., 0], boxes)


def payload_escape(center, extent, nodes, depth, radius):
    low, high = center - extent, center + extent
    lower, upper = nodes.amin(1), nodes.amax(1)
    outside = ((low[:, :2] > upper[:, :2] + radius) | (high[:, :2] < lower[:, :2] - radius)).any(1)
    below = high[:, 2] < lower[:, 2] - radius
    side = outside & (high[:, 2] < upper[:, 2] - radius)
    return (depth <= 0.)[:, None] & torch.stack((below, side), -1)


def seat_on_segments(nodes, edges, offset, rotation, half, spheres, radius):
    position = nodes.mean(1) + offset
    ends = nodes[:, edges]

    def clearance():
        first, second = (ends - position[:, None, None]).unbind(2)
        boxes = closest_box_exact(first @ rotation, second @ rotation, half)[2]
        balls = sphere_distance(first, second, half[..., 0])[2]
        return torch.where(spheres, balls, boxes).amin(1) - radius

    low = nodes[..., 2].amin(1)
    high = nodes[..., 2].amax(1) + payload_extent(rotation, half, spheres)[:, 2] + radius
    for _ in range(20):
        position[:, 2] = (low + high) / 2
        clear = clearance() > 0.
        high = torch.where(clear, position[:, 2], high)
        low = torch.where(clear, low, position[:, 2])
    position[:, 2] = high
    return position, clearance()
