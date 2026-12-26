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


def cube_grid_contact(center, rotation, velocity, omega, nodes, node_velocity, edges,
                      half, rope_radius, stiffness, damping, friction, max_force, entry_normal=None, spheres=None,
                      shared_nodes=False):
    first, second = (nodes[:, edges] - center[:, None, None]).unbind(2)
    fraction, local_normal, distance = closest_segment_box(first @ rotation, second @ rotation, half)
    if entry_normal is not None:
        tangent_contact = (distance >= 0.) & (distance < rope_radius)
        retained = (distance < 0.) & entry_normal.any(dim=-1)
        local_normal = torch.where(retained[..., None], entry_normal, local_normal)
        entry_normal.copy_(torch.where((tangent_contact | retained | (distance < 0.))[..., None], local_normal, 0.))
    normal = -local_normal @ rotation.transpose(-1, -2)
    if spheres is not None:
        span = second - first
        radial_fraction = (-(span * first).sum(-1) / span.square().sum(-1).clamp_min(1e-20)).clamp(0., 1.)
        radial = first.lerp(second, radial_fraction[..., None])
        length = radial.norm(dim=-1)
        fraction = torch.where(spheres, radial_fraction, fraction)
        normal = torch.where(spheres[..., None], -radial / length[..., None].clamp_min(1e-12), normal)
        distance = torch.where(spheres, length - half[..., 0], distance)
    arm = first.lerp(second, fraction[..., None])
    speed_first, speed_second = node_velocity[:, edges].unbind(2)
    slip = speed_first.lerp(speed_second, fraction[..., None]) - velocity[:, None] - torch.linalg.cross(omega[:, None], arm)
    approach = (slip * normal).sum(dim=-1)
    depth = (rope_radius - distance).clamp_min(0)
    magnitude = (stiffness * depth + damping * approach).clamp(0., max_force) * (depth > 0.)
    if shared_nodes:
        endpoint = ((fraction <= 1e-6) | (fraction >= 1.-1e-6)) & (depth > 0.)
        index = torch.where(fraction < .5, edges[:,0], edges[:,1])
        counts = torch.zeros_like(nodes[...,0]).scatter_add_(1,index,endpoint.to(depth.dtype))
        magnitude = magnitude / torch.where(endpoint,counts.gather(1,index),1.)
    tangent = slip - approach[..., None] * normal
    force = magnitude[..., None] * (normal + friction * tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(.12))
    reaction = torch.zeros_like(nodes)
    reaction.index_add_(1, edges[:, 0], -force * (1 - fraction[..., None]))
    reaction.index_add_(1, edges[:, 1], -force * fraction[..., None])
    upward = ((normal[..., 2] > .2) & (arm[..., 2] < 0.) & (magnitude > 0.)).any(dim=1)
    return force.sum(1), torch.linalg.cross(arm, force).sum(1), reaction, depth.amax(1), upward
