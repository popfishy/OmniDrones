"""Segment contact for the original quadrilateral net grid."""

import torch
import torch.nn.functional as functional


def rope_grid_contact(center, rotation, velocity, omega, nodes, node_velocity, edges,
                      offsets, radii, rope_radius, stiffness, damping, friction, max_force):
    """Use one unilateral contact per edge against the closest overlapping target part."""
    first, second = (nodes[:, edges] - center[:, None, None]).unbind(2)
    start = (first @ rotation)[:, :, None] - offsets
    span = ((second - first) @ rotation)[:, :, None]
    axes = radii + rope_radius
    normalized_start = start / axes
    normalized_span = span / axes
    fraction = (-(normalized_start * normalized_span).sum(-1)
                / normalized_span.square().sum(-1).clamp_min(1e-12)).clamp(0, 1)
    closest = normalized_start + normalized_span * fraction[..., None]
    distance = closest.norm(dim=-1)
    gradient = -closest / axes
    stretch = (gradient.norm(dim=-1) / distance.clamp_min(1e-6)).clamp_min(1 / axes.amax(-1))
    depth = (1 - distance).clamp_min(0) / stretch
    depth, part = depth.max(dim=2)
    selection = part[..., None, None].expand(-1, -1, 1, 3)
    local_normal = gradient.gather(2, selection).squeeze(2)
    fallback = torch.zeros_like(local_normal)
    fallback[..., 2] = 1.
    local_normal = torch.where(local_normal.norm(dim=-1, keepdim=True) > 1e-8, local_normal, fallback)
    normal = functional.normalize(local_normal @ rotation.transpose(-1, -2), dim=-1)
    fraction = fraction.gather(2, part[..., None]).squeeze(2)
    arm = first.lerp(second, fraction[..., None])
    speed_first, speed_second = node_velocity[:, edges].unbind(2)
    slip = speed_first.lerp(speed_second, fraction[..., None]) - velocity[:, None] - torch.linalg.cross(omega[:, None], arm)
    approach = (slip * normal).sum(-1)
    magnitude = (stiffness * depth + damping * approach).clamp(0, max_force) * (depth > 0)
    tangent = slip - approach[..., None] * normal
    force = magnitude[..., None] * (normal + friction * tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(.12))
    reaction = torch.zeros_like(nodes)
    reaction.index_add_(1, edges[:, 0], -force * (1 - fraction[..., None]))
    reaction.index_add_(1, edges[:, 1], -force * fraction[..., None])
    return (force.sum(1), torch.linalg.cross(arm, force).sum(1), reaction, depth.amax(1),
            (magnitude * approach).sum(1) / magnitude.sum(1).clamp_min(1e-12))


def grid_clearance(center, nodes, cells):
    """Interpolate cell heights for passage diagnostics only. Cells exert no force."""
    corner, east, south, diagonal = nodes[:, cells].unbind(2)
    east, south, diagonal = east - corner, south - corner, diagonal - east - south + corner
    offset = center[:, None] - corner
    along = torch.full_like(offset[..., 0], .5)
    across = along.clone()
    for _ in range(4):
        first = east + across[..., None] * diagonal
        second = south + along[..., None] * diagonal
        residual = offset - along[..., None] * east - across[..., None] * second
        determinant = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
        valid = determinant.abs() > 1e-8
        divisor = torch.where(valid, determinant, 1.)
        along += (residual[..., 0] * second[..., 1] - residual[..., 1] * second[..., 0]) / divisor
        across += (first[..., 0] * residual[..., 1] - first[..., 1] * residual[..., 0]) / divisor
    residual = offset - along[..., None] * east - across[..., None] * south - (along * across)[..., None] * diagonal
    inside = valid & (along >= -1e-5) & (along <= 1.00001) & (across >= -1e-5) & (across <= 1.00001)
    inside &= residual[..., :2].abs().amax(-1) < 1e-5
    return residual[..., 2].masked_fill(~inside, torch.inf).amin(1), inside.any(1)
