"""Fast, Kit-free regression checks for NetCapture learning semantics."""

import importlib.util
from pathlib import Path

import torch
from omegaconf import OmegaConf

from omni_drones.learning.ppo.mappo import Actor, MAPPO, resolve_gae_parameters
from omni_drones.learning.utils.valuenorm import ValueNorm1


PROJECT_ROOT = Path(__file__).resolve().parents[2]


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
        {"start_frame": 6_000_000},
        {"start_frame": 14_000_000},
    ]
    assert curriculum_stage_from_frames(stages, 0) == 0
    assert curriculum_stage_from_frames(stages, 6_000_000) == 1
    assert curriculum_stage_from_frames(stages, 13_999_999) == 1
    assert curriculum_stage_from_frames(stages, 14_000_000) == 2
    assert curriculum_stage_from_frames(stages, 0, manual_stage=2) == 2

    algo_cfg = OmegaConf.merge(
        OmegaConf.load(PROJECT_ROOT / "cfg/algo/mappo.yaml"),
        OmegaConf.load(PROJECT_ROOT / "cfg/algo/mappo_netcapture.yaml"),
    )
    gamma, gae_lambda = resolve_gae_parameters(algo_cfg)
    assert gamma == 0.995
    assert gae_lambda == 0.95
    assert algo_cfg.entropy_coef == 0.01
    assert algo_cfg.action_std_init == 0.25
    assert algo_cfg.action_std_min == 0.08

    actor = Actor(action_dim=4, initial_std=0.25, min_std=0.08)
    actor(torch.zeros(2, 8))
    actor.reset_output_parameters()
    with torch.no_grad():
        actor.actor_std.fill_(-20.0)
    _, scale = actor(torch.zeros(2, 8))
    assert torch.all(scale >= 0.08)

    policy = MAPPO.__new__(MAPPO)
    policy.minimum_action_std = 0.08
    policy.curriculum_action_std_reset = 0.25
    policy.actor = torch.nn.Sequential(actor)
    policy.actor_opt = torch.optim.Adam(policy.actor.parameters(), lr=1.0e-3)
    policy.value_norm = ValueNorm1(input_shape=1)
    policy.value_norm.update(torch.tensor([[5.0], [7.0]]))
    reset_info = policy.on_curriculum_stage_change()
    assert reset_info == {"action_std": 0.25, "parameters_reset": 1}
    assert torch.allclose(
        actor.actor_std.exp(), torch.full_like(actor.actor_std, 0.25)
    )
    assert policy.value_norm.debiasing_term.item() == 0.0

    dist = TanhNormalWithEntropy(
        loc=torch.zeros(4096, 4),
        scale=torch.full((4096, 4), 0.25),
        low=-1.0,
        high=1.0,
        event_dims=1,
    )
    actions = dist.rsample()
    assert (actions > -1.0).all() and (actions < 1.0).all()
    assert torch.isfinite(dist.log_prob(actions)).all()
    assert torch.isfinite(dist.entropy()).all()

    print(
        "PASS: bounded actions, GAE config, std floor, and learning contract; "
        f"hover_step={hover_reward:.4f}, "
        f"freefall_step={freefall_reward:.4f}, "
        f"freefall_episode={freefall_episode_return:.4f}"
    )


if __name__ == "__main__":
    main()
