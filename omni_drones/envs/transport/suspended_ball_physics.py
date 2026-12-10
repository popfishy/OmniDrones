"""Tension-only suspension and unilateral sphere contact on the measured net mesh."""

import torch
import torch.nn.functional as F


def suspension_force(ball, velocity, anchor, rest_length, stiffness, damping):
    span = anchor - ball
    length = span.norm(dim=-1)
    direction = F.normalize(span, dim=-1)
    extension = length - rest_length
    tension = (stiffness * extension - damping * (velocity * direction).sum(-1)).clamp_min(0)
    return direction, torch.where(extension >= 0, tension, 0.0)


def closest_triangle_contact(ball, triangles):
    """Return the closest point and barycentric weights on each mesh triangle."""
    first, second, third = triangles.unbind(-2)
    edges = second - first, third - first
    relative = ball[:, None] - first
    aa = (edges[0] * edges[0]).sum(-1)
    ab = (edges[0] * edges[1]).sum(-1)
    bb = (edges[1] * edges[1]).sum(-1)
    ar = (edges[0] * relative).sum(-1)
    br = (edges[1] * relative).sum(-1)
    area_squared = aa * bb - ab.square()
    denominator = area_squared.clamp_min(1e-12)
    second_weight = (bb * ar - ab * br) / denominator
    third_weight = (aa * br - ab * ar) / denominator
    face = torch.stack((1 - second_weight - third_weight, second_weight, third_weight), dim=-1)
    start = triangles
    edge = triangles.roll(-1, dims=-2) - start
    scale = (((ball[:, None, None] - start) * edge).sum(-1) / edge.square().sum(-1).clamp_min(1e-12)).clamp(0, 1)
    eye = torch.eye(3, device=triangles.device, dtype=triangles.dtype)
    sides = (1 - scale[..., None]) * eye + scale[..., None] * eye.roll(1, dims=-1)
    candidates = torch.cat((face.unsqueeze(-2), sides), dim=-2)
    points = candidates @ triangles
    distances = (ball[:, None, None] - points).square().sum(-1)
    distances[..., 0].masked_fill_((face < 0).any(-1) | (area_squared <= 1e-12), float('inf'))
    choice = distances.argmin(-1)
    index = choice[..., None, None].expand(-1, -1, 1, 3)
    return points.gather(-2, index).squeeze(-2), candidates.gather(-2, index).squeeze(-2)


def sphere_contact(ball, velocity, omega, nodes, node_velocity, topology, radius, stiffness, damping, friction,
                   *, return_patch=False):
    """Compute the strongest contact per env without counting a shared edge twice."""
    triangles = nodes[:, topology]
    points, weights = closest_triangle_contact(ball, triangles)
    delta = ball[:, None] - points
    distance = delta.norm(dim=-1)
    indices = distance.argmin(-1)
    batch = torch.arange(len(ball), device=ball.device)
    ids = topology[indices]
    weights = weights[batch, indices]
    normal = F.normalize(delta[batch, indices], dim=-1)
    penetration = (radius - distance[batch, indices]).clamp_min(0)
    mesh_velocity = (node_velocity[batch[:, None], ids] * weights[..., None]).sum(1)
    arm = -radius * normal
    slip = mesh_velocity - velocity - torch.cross(omega, arm, dim=-1)
    approach = (slip * normal).sum(-1)
    magnitude = (stiffness * penetration + damping * approach).clamp(0, 3.0) * (penetration > 0)
    tangent = slip - approach[:, None] * normal
    tangential_force = tangent * (friction * magnitude / tangent.norm(dim=-1).clamp_min(0.20))[:, None]
    force = normal * magnitude[:, None] + tangential_force
    reaction = torch.zeros_like(nodes)
    reaction[batch[:, None], ids] = -weights[..., None] * force[:, None]
    result = force, torch.cross(arm, tangential_force, dim=-1), reaction, penetration
    if return_patch:
        patch = triangles[batch, indices]
        a, b, c = patch.unbind(1)
        patch_normal = F.normalize(torch.cross(b-a, c-a, dim=-1), dim=-1)
        local_tilt = torch.atan2(patch_normal[:, :2].norm(dim=-1), patch_normal[:, 2].abs()).rad2deg()
        return (*result, local_tilt)
    return result
