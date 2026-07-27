"""Pure-tensor helpers for the staged NetCapture objective.

This module deliberately has no Isaac Sim imports so the capture geometry,
speed schedule, and reward shaping can be regression-tested on CPU.
"""

from typing import Dict

import torch
import torch.nn.functional as F


SUPPORTED = 0
RELEASED = 1
CAPTURED = 2
MISSED = 3
DROPPED = 4
NUM_CAPTURE_PHASES = 5


def phase_one_hot(phase: torch.Tensor) -> torch.Tensor:
    """Return a finite one-hot encoding for the capture state."""
    return F.one_hot(
        phase.long().clamp(0, NUM_CAPTURE_PHASES - 1),
        NUM_CAPTURE_PHASES,
    ).to(dtype=torch.float32)


def reference_speed(
    distance: torch.Tensor,
    *,
    cruise_speed: float = 2.0,
    brake_distance: float = 3.0,
    near_distance: float = 0.5,
    near_speed: float = 0.2,
) -> torch.Tensor:
    """Piecewise-linear fast-approach/slow-capture speed profile."""
    span = max(float(brake_distance) - float(near_distance), 1.0e-6)
    blend = ((distance - near_distance) / span).clamp(0.0, 1.0)
    return near_speed + (cruise_speed - near_speed) * blend


def capture_geometry(
    net_centre: torch.Tensor,
    net_normal: torch.Tensor,
    target_pos: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Resolve target displacement into signed normal and planar components."""
    normal = F.normalize(net_normal, dim=-1)
    relative = target_pos - net_centre
    normal_gap = (relative * normal).sum(dim=-1, keepdim=True)
    planar_vector = relative - normal_gap * normal
    planar_error = torch.linalg.vector_norm(
        planar_vector, dim=-1, keepdim=True
    )
    return {
        "relative": relative,
        "normal_gap": normal_gap,
        "planar_vector": planar_vector,
        "planar_error": planar_error,
    }


def capture_transition_masks(
    *,
    phase: torch.Tensor,
    previous_gap: torch.Tensor,
    normal_gap: torch.Tensor,
    normal_relative_speed: torch.Tensor,
    planar_error: torch.Tensor,
    relative_speed: torch.Tensor,
    target_height: torch.Tensor,
    entry_gap: float,
    capture_radius: float,
    drop_radius: float,
    impact_speed_limit: float,
) -> Dict[str, torch.Tensor]:
    """Pure geometric masks for valid crossing, miss, and post-catch drop."""
    phase_column = phase.reshape(-1, 1)
    released = phase_column == RELEASED
    captured = phase_column == CAPTURED
    valid_crossing = (
        released
        & (previous_gap > entry_gap)
        & (normal_gap <= entry_gap)
        & (normal_gap > -0.05)
        & (normal_relative_speed < 0.0)
        & (planar_error < capture_radius)
        & (relative_speed < impact_speed_limit)
    )
    missed = released & (
        (normal_gap < -0.15)
        | (planar_error > drop_radius)
        | (target_height < 0.20)
    )
    dropped = captured & (
        (normal_gap < -0.10)
        | (planar_error > drop_radius)
        | (target_height < 0.20)
    )
    return {
        "capture": valid_crossing,
        "missed": missed,
        "dropped": dropped,
    }


def compute_approach_reward_terms(
    *,
    distance: torch.Tensor,
    previous_distance: torch.Tensor,
    net_velocity: torch.Tensor,
    objective_direction: torch.Tensor,
    progress_weight: float,
    progress_clip: float,
    distance_scale: float,
    velocity_weight: float,
    lateral_velocity_weight: float,
    overspeed_weight: float,
    cruise_speed: float,
    brake_distance: float,
    near_distance: float,
    near_speed: float,
) -> Dict[str, torch.Tensor]:
    """Dense shaping that rewards fast transit and deliberate braking."""
    speed_ref = reference_speed(
        distance,
        cruise_speed=cruise_speed,
        brake_distance=brake_distance,
        near_distance=near_distance,
        near_speed=near_speed,
    )
    direction = F.normalize(objective_direction, dim=-1)
    forward_speed = (net_velocity * direction).sum(dim=-1, keepdim=True)
    lateral_velocity = net_velocity - forward_speed * direction
    lateral_speed = torch.linalg.vector_norm(
        lateral_velocity, dim=-1, keepdim=True
    )

    progress = (previous_distance - distance).clamp(
        -progress_clip, progress_clip
    )
    reward_progress = progress_weight * progress
    reward_distance = torch.exp(-distance_scale * distance)
    reward_velocity = velocity_weight * torch.exp(
        -torch.abs(forward_speed - speed_ref)
    )
    reward_lateral = -lateral_velocity_weight * lateral_speed.square()
    overspeed = torch.relu(forward_speed - speed_ref - 0.25)
    braking_zone = (distance < brake_distance).to(distance.dtype)
    reward_overspeed = -overspeed_weight * braking_zone * overspeed.square()

    total = (
        reward_progress
        + reward_distance
        + reward_velocity
        + reward_lateral
        + reward_overspeed
    )
    return {
        "progress": reward_progress,
        "distance": reward_distance,
        "velocity": reward_velocity,
        "lateral": reward_lateral,
        "overspeed": reward_overspeed,
        "reference_speed": speed_ref,
        "forward_speed": forward_speed,
        "lateral_speed": lateral_speed,
        "total": total,
    }


def compute_capture_proxy_force(
    *,
    support_pos: torch.Tensor,
    support_vel: torch.Tensor,
    target_pos: torch.Tensor,
    target_vel: torch.Tensor,
    net_normal: torch.Tensor,
    rest_offset: float,
    stiffness: float,
    damping: float,
    max_force: float,
    tangent_scale: float = 0.25,
) -> torch.Tensor:
    """Unilateral normal support plus weak tangential net retention."""
    normal = F.normalize(net_normal, dim=-1)
    support_to_target = target_pos - support_pos
    support_gap = (support_to_target * normal).sum(dim=-1, keepdim=True)
    compression = torch.relu(rest_offset - support_gap)
    support_relative_velocity = support_vel - target_vel
    normal_relative_speed = (
        support_relative_velocity * normal
    ).sum(dim=-1, keepdim=True)
    normal_force = torch.relu(
        stiffness * compression + damping * normal_relative_speed
    ) * normal
    tangent_error = support_to_target - support_gap * normal
    tangent_relative_velocity = (
        support_relative_velocity - normal_relative_speed * normal
    )
    tangent_force = (
        -tangent_scale * stiffness * tangent_error
        + tangent_scale * damping * tangent_relative_velocity
    )
    force = normal_force + tangent_force
    force_norm = torch.linalg.vector_norm(force, dim=-1, keepdim=True).clamp_min(
        1.0e-6
    )
    return force * torch.clamp(max_force / force_norm, max=1.0)
