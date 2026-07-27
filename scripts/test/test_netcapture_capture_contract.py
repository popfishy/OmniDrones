"""Kit-free checks for fast approach, capture geometry, and curriculum gates."""

import importlib.util
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


capture = load_module(
    "netcapture_capture",
    "omni_drones/envs/net_capture/capture.py",
)
curriculum = load_module(
    "netcapture_curriculum",
    "omni_drones/envs/net_capture/curriculum.py",
)


def test_speed_profile():
    distance = torch.tensor([[10.0], [3.0], [1.75], [0.5], [0.1]])
    expected = torch.tensor([[2.0], [2.0], [1.1], [0.2], [0.2]])
    actual = capture.reference_speed(distance)
    assert torch.allclose(actual, expected, atol=1.0e-6), (actual, expected)

    direction = torch.tensor([[1.0, 0.0, 0.0]])
    common = {
        "distance": torch.tensor([[10.0]]),
        "previous_distance": torch.tensor([[10.0]]),
        "objective_direction": direction,
        "progress_weight": 8.0,
        "progress_clip": 0.05,
        "distance_scale": 0.4,
        "velocity_weight": 0.5,
        "lateral_velocity_weight": 0.2,
        "overspeed_weight": 1.0,
        "cruise_speed": 2.0,
        "brake_distance": 3.0,
        "near_distance": 0.5,
        "near_speed": 0.2,
    }
    fast = capture.compute_approach_reward_terms(
        net_velocity=torch.tensor([[2.0, 0.0, 0.0]]), **common
    )
    slow = capture.compute_approach_reward_terms(
        net_velocity=torch.tensor([[0.2, 0.0, 0.0]]), **common
    )
    assert fast["total"].item() > slow["total"].item()

    common["distance"] = torch.tensor([[0.5]])
    common["previous_distance"] = torch.tensor([[0.5]])
    gentle = capture.compute_approach_reward_terms(
        net_velocity=torch.tensor([[0.2, 0.0, 0.0]]), **common
    )
    rushing = capture.compute_approach_reward_terms(
        net_velocity=torch.tensor([[2.0, 0.0, 0.0]]), **common
    )
    assert gentle["total"].item() > rushing["total"].item()


def test_capture_geometry_and_transitions():
    geometry = capture.capture_geometry(
        torch.tensor([[0.0, 0.0, 1.0]]),
        torch.tensor([[0.0, 0.0, 1.0]]),
        torch.tensor([[0.2, 0.0, 1.15]]),
    )
    assert torch.allclose(geometry["normal_gap"], torch.tensor([[0.15]]))
    assert torch.allclose(geometry["planar_error"], torch.tensor([[0.20]]))

    base = {
        "phase": torch.tensor([capture.RELEASED]),
        "previous_gap": torch.tensor([[0.20]]),
        "normal_gap": torch.tensor([[0.14]]),
        "normal_relative_speed": torch.tensor([[-0.30]]),
        "planar_error": torch.tensor([[0.20]]),
        "relative_speed": torch.tensor([[0.40]]),
        "target_height": torch.tensor([[3.0]]),
        "entry_gap": 0.15,
        "capture_radius": 0.35,
        "drop_radius": 0.55,
        "impact_speed_limit": 0.75,
    }
    masks = capture.capture_transition_masks(**base)
    assert masks["capture"].item()
    assert not masks["missed"].item()

    wrong_direction = dict(base)
    wrong_direction["normal_relative_speed"] = torch.tensor([[0.30]])
    assert not capture.capture_transition_masks(**wrong_direction)["capture"].item()

    high_impact = dict(base)
    high_impact["relative_speed"] = torch.tensor([[0.90]])
    assert not capture.capture_transition_masks(**high_impact)["capture"].item()

    side_miss = dict(base)
    side_miss["planar_error"] = torch.tensor([[0.60]])
    assert capture.capture_transition_masks(**side_miss)["missed"].item()

    dropped = dict(base)
    dropped["phase"] = torch.tensor([capture.CAPTURED])
    dropped["normal_gap"] = torch.tensor([[-0.11]])
    assert capture.capture_transition_masks(**dropped)["dropped"].item()
    phases = capture.phase_one_hot(
        torch.tensor(
            [
                capture.SUPPORTED,
                capture.RELEASED,
                capture.CAPTURED,
                capture.MISSED,
                capture.DROPPED,
            ]
        )
    )
    assert phases.shape == (5, 5)
    assert torch.all(phases.sum(-1) == 1.0)

    support_force = capture.compute_capture_proxy_force(
        support_pos=torch.zeros(1, 3),
        support_vel=torch.zeros(1, 3),
        target_pos=torch.tensor([[0.0, 0.0, 0.10]]),
        target_vel=torch.zeros(1, 3),
        net_normal=torch.tensor([[0.0, 0.0, 1.0]]),
        rest_offset=0.15,
        stiffness=8.0,
        damping=0.6,
        max_force=1.5,
    )
    assert support_force[0, 2] > 0.0
    assert support_force.norm() <= 1.5 + 1.0e-6
    above_net_force = capture.compute_capture_proxy_force(
        support_pos=torch.zeros(1, 3),
        support_vel=torch.zeros(1, 3),
        target_pos=torch.tensor([[0.0, 0.0, 0.40]]),
        target_vel=torch.zeros(1, 3),
        net_normal=torch.tensor([[0.0, 0.0, 1.0]]),
        rest_offset=0.15,
        stiffness=8.0,
        damping=0.6,
        max_force=1.5,
    )
    assert above_net_force[0, 2] == 0.0
    distributed_node_forces = -support_force.unsqueeze(1).expand(-1, 4, -1) / 4
    assert torch.allclose(
        distributed_node_forces.sum(dim=1) + support_force,
        torch.zeros_like(support_force),
    )


def test_performance_curriculum():
    stages = [
        {
            "name": "stability",
            "min_frames": 100,
            "max_frames": 500,
            "gate": {"success_rate": {"min": 0.8}},
        },
        {
            "name": "capture",
            "min_frames": 100,
            "max_frames": 300,
            "gate": {"success_rate": {"min": 0.7}},
        },
    ]
    manager = curriculum.PerformanceCurriculum(
        stages, required_consecutive_evals=3
    )
    manager.set_total_frames(100)
    assert manager.record_evaluation({"success_rate": 0.9}).kind == "none"
    assert manager.record_evaluation({"success_rate": 0.9}).kind == "none"
    decision = manager.record_evaluation({"success_rate": 0.9})
    assert decision.kind == "advanced"
    assert manager.stage_index == 1
    assert manager.frames_in_stage == 0

    state = manager.state_dict()
    restored = curriculum.PerformanceCurriculum(
        stages, required_consecutive_evals=3
    )
    restored.load_state_dict(state)
    assert restored.state_dict() == state

    manual = curriculum.PerformanceCurriculum(
        stages, required_consecutive_evals=3, manual_stage=0
    )
    manual.load_state_dict(state)
    assert manual.stage_index == 0
    assert manual.frames_in_stage == 0
    assert manual.consecutive_passes == 0

    restored.set_total_frames(200)
    for _ in range(2):
        assert restored.record_evaluation({"success_rate": 0.8}).kind == "none"
    assert restored.record_evaluation({"success_rate": 0.8}).kind == "completed"

    blocked = curriculum.PerformanceCurriculum(stages)
    blocked.set_total_frames(500)
    decision = blocked.record_evaluation({"success_rate": 0.1})
    assert decision.kind == "blocked"
    assert blocked.stage_index == 0


def main():
    test_speed_profile()
    test_capture_geometry_and_transitions()
    test_performance_curriculum()
    print("PASS: fast approach, capture transitions, and performance gates")


if __name__ == "__main__":
    main()
