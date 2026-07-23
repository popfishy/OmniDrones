"""Pure tensor helpers for the NetCapture flight-learning objective.

This module intentionally has no Isaac Sim dependencies.  Keeping the reward
math here makes it possible to regression-test the learning contract without
starting Kit or allocating a PhysX scene.
"""

from typing import Dict, Sequence

import torch


def curriculum_stage_from_frames(
    stages: Sequence,
    frames: int,
    manual_stage: int = -1,
) -> int:
    """Return the active curriculum stage for an absolute environment frame."""
    if not stages:
        return 0
    if manual_stage >= 0:
        return min(manual_stage, len(stages) - 1)

    stage_index = 0
    for index, stage in enumerate(stages):
        start_frame = int(stage.get("start_frame", 0))
        if frames < start_frame:
            break
        stage_index = index
    return stage_index


def compute_flight_reward_terms(
    *,
    distance: torch.Tensor,
    previous_distance: torch.Tensor,
    alignment: torch.Tensor,
    uprightness: torch.Tensor,
    mean_effort: torch.Tensor,
    min_separation: torch.Tensor,
    action_smoothness: torch.Tensor,
    distance_scale: float,
    distance_weight: float,
    progress_weight: float,
    progress_clip: float,
    heading_weight: float,
    upright_weight: float,
    survival_weight: float,
    effort_weight: float,
    hover_effort: float,
    separation_weight: float,
    safe_distance: float,
    smoothness_weight: float,
) -> Dict[str, torch.Tensor]:
    """Compute additive reward terms for stable cooperative flight.

    All inputs use shape ``(..., 1)``.  In particular, the energy term is a
    small penalty relative to nominal hover effort.  Zero throttle therefore
    has no special advantage over maintaining flight.
    """
    reward_distance = distance_weight * torch.exp(-distance_scale * distance)

    progress = (previous_distance - distance).clamp(
        -progress_clip, progress_clip
    )
    reward_progress = progress_weight * progress

    heading_score = torch.square((alignment + 1.0) / 2.0)
    reward_heading = heading_weight * heading_score
    reward_upright = upright_weight * uprightness
    reward_survival = torch.full_like(distance, survival_weight)

    nominal_effort = max(float(hover_effort), 1.0e-6)
    relative_effort_error = (mean_effort - nominal_effort) / nominal_effort
    reward_effort = -effort_weight * torch.square(relative_effort_error)

    separation_score = torch.square(
        (min_separation / safe_distance).clamp(0.0, 1.0)
    )
    reward_separation = -separation_weight * (1.0 - separation_score)
    reward_smoothness = -smoothness_weight * action_smoothness

    total = (
        reward_distance
        + reward_progress
        + reward_heading
        + reward_upright
        + reward_survival
        + reward_effort
        + reward_separation
        + reward_smoothness
    )
    return {
        "distance": reward_distance,
        "progress": reward_progress,
        "heading": reward_heading,
        "upright": reward_upright,
        "survival": reward_survival,
        "effort": reward_effort,
        "separation": reward_separation,
        "smoothness": reward_smoothness,
        "total": total,
    }
