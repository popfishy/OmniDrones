"""Collision and crossing checks for component bounds, in gate-local metres."""

import torch


def gate_transition(previous_min, previous_max, current_min, current_max, post_y, radius, height):
    contact, invalid, fully_behind, _ = gate_sweep(
        previous_min, previous_max, current_min, current_max, post_y, radius, height
    )
    return contact, invalid, fully_behind


def gate_sweep(previous_min, previous_max, current_min, current_max, post_y, radius, height):
    # Swept AABBs enclose the linear motion of the supplied component bounds.
    # The collision test may conservatively reject a pass near a curved edge.
    lower = torch.minimum(previous_min, current_min)
    upper = torch.maximum(previous_max, current_max)
    zeros = torch.zeros_like(lower[..., 0])
    dx = torch.maximum(torch.maximum(lower[..., 0], -upper[..., 0]), zeros)
    dy = torch.maximum(lower[..., 1, None] - post_y, post_y - upper[..., 1, None]).clamp_min(0)
    overlaps_height = (lower[..., 2] <= height) & (upper[..., 2] >= 0)
    contact = (dx[..., None].square() + dy.square() <= radius**2).any(-1) & overlaps_height
    crosses_plane = (lower[..., 0] <= 0) & (upper[..., 0] >= 0)
    inside_opening = (
        (lower[..., 1] > post_y[..., 0] + radius)
        & (upper[..., 1] < post_y[..., 1] - radius)
        & (lower[..., 2] > 0)
        & (upper[..., 2] < height)
    )
    invalid = (crosses_plane & ~inside_opening).any(-1)
    fully_behind = (current_min[..., 0] > radius).all(-1)
    return contact.any(-1), invalid, fully_behind, crosses_plane.any(-1)
