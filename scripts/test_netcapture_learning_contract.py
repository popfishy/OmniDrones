"""Fast, Kit-free regression checks for NetCapture learning semantics."""

import importlib.util
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reward_module = load_module(
    "netcapture_flight_reward",
    "omni_drones/envs/net_capture/flight_reward.py",
)
distribution_module = load_module(
    "netcapture_distributions",
    "omni_drones/learning/modules/distributions.py",
)
compute_flight_reward_terms = reward_module.compute_flight_reward_terms
curriculum_stage_from_frames = reward_module.curriculum_stage_from_frames
TanhNormalWithEntropy = distribution_module.TanhNormalWithEntropy


REWARD_KWARGS = {
    "distance_scale": 0.8,
    "distance_weight": 1.0,
    "progress_weight": 8.0,
    "progress_clip": 0.05,
    "heading_weight": 0.1,
    "upright_weight": 0.05,
    "survival_weight": 0.05,
    "effort_weight": 0.02,
    "hover_effort": 2.6,
    "separation_weight": 0.25,
    "safe_distance": 0.8,
    "smoothness_weight": 0.005,
}


def reward(distance, previous_distance, effort):
    one = torch.ones(1, 1)
    return compute_flight_reward_terms(
        distance=torch.full_like(one, distance),
        previous_distance=torch.full_like(one, previous_distance),
        alignment=one,
        uprightness=one,
        mean_effort=torch.full_like(one, effort),
        min_separation=one,
        action_smoothness=torch.zeros_like(one),
        **REWARD_KWARGS,
    )["total"].item()


def main():
    hover_reward = reward(distance=0.10, previous_distance=0.10, effort=2.6)
    freefall_reward = reward(distance=2.50, previous_distance=2.50, effort=0.0)
    freefall_episode_return = 51 * freefall_reward - 30.0
    assert hover_reward > freefall_reward
    assert freefall_episode_return < 0.0

    stages = [
        {"start_frame": 0},
        {"start_frame": 2_000_000},
        {"start_frame": 8_000_000},
        {"start_frame": 20_000_000},
    ]
    assert curriculum_stage_from_frames(stages, 0) == 0
    assert curriculum_stage_from_frames(stages, 2_000_000) == 1
    assert curriculum_stage_from_frames(stages, 19_999_999) == 2
    assert curriculum_stage_from_frames(stages, 20_000_000) == 3
    assert curriculum_stage_from_frames(stages, 0, manual_stage=2) == 2

    dist = TanhNormalWithEntropy(
        loc=torch.zeros(4096, 4),
        scale=torch.full((4096, 4), 0.15),
        low=-1.0,
        high=1.0,
        event_dims=1,
    )
    actions = dist.rsample()
    assert (actions > -1.0).all() and (actions < 1.0).all()
    assert torch.isfinite(dist.log_prob(actions)).all()
    assert torch.isfinite(dist.entropy()).all()

    print(
        "PASS: bounded actions and learning contract; "
        f"hover_step={hover_reward:.4f}, "
        f"freefall_step={freefall_reward:.4f}, "
        f"freefall_episode={freefall_episode_return:.4f}"
    )


if __name__ == "__main__":
    main()
