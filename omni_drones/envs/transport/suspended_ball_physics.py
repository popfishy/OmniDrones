"""Tension-only suspension and sphere contact on open net strands."""

import torch
import torch.nn.functional as F


def suspension_force(ball, velocity, anchor, rest_length, stiffness, damping):
    span = anchor - ball
    length = span.norm(dim=-1)
    direction = F.normalize(span, dim=-1)
    extension = length - rest_length
    tension = (stiffness * extension - damping * (velocity * direction).sum(-1)).clamp_min(0)
    return direction, torch.where(extension >= 0, tension, 0.0)


def sphere_contact(ball, velocity, omega, nodes, node_velocity, edges, radius, stiffness, damping, friction,
                   *, rope_radius, diagnostics=None):
    """Apply one bounded contact at the nearest physical strand, never across a hole."""
    first, second = (nodes[:, edges] - ball[:, None, None]).unbind(2)
    span = second - first
    fraction = (-(first * span).sum(-1) / span.square().sum(-1).clamp_min(1e-12)).clamp(0., 1.)
    closest = first.lerp(second, fraction[..., None])
    distance, indices = closest.norm(dim=-1).min(dim=-1)
    batch = torch.arange(len(ball), device=ball.device)
    ids = edges[indices]
    fraction = fraction[batch, indices]
    arm = closest[batch, indices]
    fallback = torch.zeros_like(arm)
    fallback[:, 2] = 1.
    normal = torch.where(distance[:, None] > 1e-8, F.normalize(-arm, dim=-1), fallback)
    penetration = (radius + rope_radius - distance).clamp_min(0.)
    first_velocity, second_velocity = node_velocity[batch[:, None], ids].unbind(1)
    mesh_velocity = first_velocity.lerp(second_velocity, fraction[:, None])
    slip = mesh_velocity - velocity - torch.cross(omega, arm, dim=-1)
    approach = (slip * normal).sum(-1)
    magnitude = (stiffness * penetration + damping * approach).clamp(0, 3.0) * (penetration > 0)
    tangent = slip - approach[:, None] * normal
    tangential_force = tangent * (friction * magnitude / tangent.norm(dim=-1).clamp_min(0.20))[:, None]
    force = normal * magnitude[:, None] + tangential_force
    reaction = torch.zeros_like(nodes)
    reaction[batch, ids[:, 0]] = -(1. - fraction[:, None]) * force
    reaction[batch, ids[:, 1]] = -fraction[:, None] * force
    if diagnostics is not None:
        diagnostics.update(edge=indices, direction=normal, slip=tangent, friction_force=tangential_force,
                           reaction_error=(reaction.sum(1) + force).norm(dim=-1), approach=approach)
    tilt = torch.atan2(normal[:, :2].norm(dim=-1), normal[:, 2].abs()).rad2deg()
    return force, torch.linalg.cross(arm, force), reaction, penetration, tilt, magnitude
