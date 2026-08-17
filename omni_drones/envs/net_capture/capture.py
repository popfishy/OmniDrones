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

PRIMARY_VARIANT = 0
NEAR_VARIANT = 1
CAPTURED_VARIANT = 2


def capture_failures_enabled(task_mode: str) -> bool:
    """Only capture stages terminate on a missed or dropped target."""
    return str(task_mode) in ("near_capture", "full_capture")


def loaded_equilibrium_gap(
    *,
    target_mass: float,
    gravity: float,
    rest_offset: float,
    stiffness: float,
    minimum_gap: float = -0.04,
) -> float:
    """Return the proxy gap whose spring force balances target gravity."""
    compression = max(float(target_mass), 0.0) * abs(float(gravity)) / max(
        float(stiffness), 1.0e-6
    )
    return max(float(minimum_gap), float(rest_offset) - compression)


def episode_variant_from_uniform(
    samples: torch.Tensor,
    *,
    near_probability: float,
    captured_probability: float,
) -> torch.Tensor:
    """Map uniform samples to primary, near-capture, or captured starts."""
    near_probability = max(0.0, min(float(near_probability), 1.0))
    captured_probability = max(0.0, min(float(captured_probability), 1.0))
    if near_probability + captured_probability > 1.0 + 1.0e-6:
        raise ValueError("episode variant probabilities must sum to at most one")
    variants = torch.full_like(samples, PRIMARY_VARIANT, dtype=torch.long)
    variants = torch.where(
        samples < captured_probability,
        torch.full_like(variants, CAPTURED_VARIANT),
        variants,
    )
    near_mask = (samples >= captured_probability) & (
        samples < captured_probability + near_probability
    )
    return torch.where(
        near_mask, torch.full_like(variants, NEAR_VARIANT), variants
    )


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


def _clamp_vector_norm(vector: torch.Tensor, maximum: float) -> torch.Tensor:
    maximum = max(float(maximum), 0.0)
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True).clamp_min(1.0e-6)
    return vector * torch.clamp(maximum / norm, max=1.0)


def compute_guidance_velocity(
    *,
    staging_error: torch.Tensor,
    net_velocity: torch.Tensor,
    phase: torch.Tensor,
    planar_vector: torch.Tensor,
    net_normal: torch.Tensor,
    cruise_speed: float,
    brake_distance: float,
    near_distance: float,
    near_speed: float,
    vertical_speed: float,
    vertical_gain: float,
    vertical_damping: float,
    near_position_gain: float,
    near_velocity_gain: float,
    release_planar_gain: float,
    release_damping: float,
    scoop_speed: float,
) -> torch.Tensor:
    """Return a phase-aware team velocity prior in the world frame."""
    horizontal_error = staging_error[..., :2]
    horizontal_distance = torch.linalg.vector_norm(
        horizontal_error, dim=-1, keepdim=True
    )
    horizontal_direction = F.normalize(horizontal_error, dim=-1)
    scheduled_speed = reference_speed(
        horizontal_distance,
        cruise_speed=cruise_speed,
        brake_distance=brake_distance,
        near_distance=near_distance,
        near_speed=near_speed,
    )
    transit_xy = horizontal_direction * scheduled_speed
    hold_xy = near_position_gain * horizontal_error - (
        near_velocity_gain * net_velocity[..., :2]
    )
    hold_xy = _clamp_vector_norm(hold_xy, near_speed)
    supported_xy = torch.where(
        horizontal_distance <= near_distance, hold_xy, transit_xy
    )
    supported_z = (
        vertical_gain * staging_error[..., 2:3]
        - vertical_damping * net_velocity[..., 2:3]
    ).clamp(min=-float(vertical_speed), max=float(vertical_speed))
    supported_velocity = torch.cat([supported_xy, supported_z], dim=-1)

    release_planar = (
        release_planar_gain * planar_vector - release_damping * net_velocity
    )
    release_planar = _clamp_vector_norm(release_planar, near_speed)
    release_velocity = release_planar + F.normalize(net_normal, dim=-1) * float(
        scoop_speed
    )

    phase_column = phase.reshape(-1, 1)
    zeros = torch.zeros_like(supported_velocity)
    return torch.where(
        phase_column == SUPPORTED,
        supported_velocity,
        torch.where(phase_column == RELEASED, release_velocity, zeros),
    )


def compute_guided_reward_terms(
    *,
    distance: torch.Tensor,
    previous_distance: torch.Tensor,
    net_velocity: torch.Tensor,
    reference_velocity: torch.Tensor,
    formation_error: torch.Tensor,
    net_up: torch.Tensor,
    attachment_error: torch.Tensor,
    virtual_edge_error: torch.Tensor,
    residual_velocity: torch.Tensor,
    action_smoothness: torch.Tensor,
    progress_weight: float,
    progress_clip: float,
    velocity_weight: float,
    formation_weight: float,
    tilt_weight: float,
    connection_weight: float,
    attachment_error_scale: float,
    virtual_edge_error_scale: float,
    residual_weight: float,
    smoothness_weight: float,
    time_penalty: float,
) -> Dict[str, torch.Tensor]:
    """Negative-cost shaping whose optimum is zero apart from task progress."""
    progress = (previous_distance - distance).clamp(
        -float(progress_clip), float(progress_clip)
    )
    reward_progress = float(progress_weight) * progress
    reward_velocity = -float(velocity_weight) * torch.sum(
        torch.square(net_velocity - reference_velocity), dim=-1, keepdim=True
    )
    reward_formation = -float(formation_weight) * torch.mean(
        torch.square(formation_error), dim=(-1, -2), keepdim=False
    ).unsqueeze(-1)
    reward_tilt = -float(tilt_weight) * torch.square(1.0 - net_up)
    attachment_ratio = attachment_error / max(
        float(attachment_error_scale), 1.0e-6
    )
    virtual_ratio = virtual_edge_error / max(
        float(virtual_edge_error_scale), 1.0e-6
    )
    reward_connection = -float(connection_weight) * (
        attachment_ratio.square() + virtual_ratio.square()
    )
    reward_residual = -float(residual_weight) * torch.mean(
        torch.square(residual_velocity), dim=(-1, -2), keepdim=False
    ).unsqueeze(-1)
    reward_smoothness = -float(smoothness_weight) * action_smoothness
    reward_time = torch.full_like(distance, -float(time_penalty))
    total = (
        reward_progress
        + reward_velocity
        + reward_formation
        + reward_tilt
        + reward_connection
        + reward_residual
        + reward_smoothness
        + reward_time
    )
    return {
        "progress": reward_progress,
        "velocity": reward_velocity,
        "formation": reward_formation,
        "tilt": reward_tilt,
        "connection": reward_connection,
        "residual": reward_residual,
        "smoothness": reward_smoothness,
        "time": reward_time,
        "total": total,
    }


def compute_capture_phase_reward_terms(
    *,
    phase: torch.Tensor,
    planar_error: torch.Tensor,
    normal_gap: torch.Tensor,
    relative_speed: torch.Tensor,
    entry_gap: torch.Tensor,
    rest_offset: float,
    planar_weight: float,
    gap_weight: float,
    relative_speed_weight: float,
) -> Dict[str, torch.Tensor]:
    """Return phase costs with the same zero optimum before and after capture."""
    phase_column = phase.reshape(-1, 1)
    released_cost = (
        float(planar_weight) * planar_error.square()
        + float(gap_weight) * torch.square(normal_gap - entry_gap)
        + float(relative_speed_weight) * relative_speed.square()
    )
    captured_cost = (
        float(planar_weight) * planar_error.square()
        + float(gap_weight) * torch.square(normal_gap - float(rest_offset))
        + float(relative_speed_weight) * relative_speed.square()
    )
    reward = torch.where(
        phase_column == RELEASED,
        -released_cost,
        torch.where(phase_column == CAPTURED, -captured_cost, 0.0),
    )
    return {
        "released": -released_cost,
        "captured": -captured_cost,
        "total": reward,
    }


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
