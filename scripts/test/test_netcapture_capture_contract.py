"""Kit-free checks for residual guidance, capture rewards, and curriculum."""

import importlib.util
from pathlib import Path

import torch
from omegaconf import OmegaConf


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

    guidance_kwargs = {
        "net_velocity": torch.zeros(1, 3),
        "planar_vector": torch.zeros(1, 3),
        "net_normal": torch.tensor([[0.0, 0.0, 1.0]]),
        "cruise_speed": 2.0,
        "brake_distance": 3.0,
        "near_distance": 0.5,
        "near_speed": 0.2,
        "vertical_speed": 0.6,
        "vertical_gain": 1.0,
        "vertical_damping": 0.5,
        "near_position_gain": 1.0,
        "near_velocity_gain": 0.5,
        "release_planar_gain": 1.0,
        "release_damping": 0.5,
        "scoop_speed": 0.225,
    }
    far = capture.compute_guidance_velocity(
        staging_error=torch.tensor([[10.0, 0.0, 0.0]]),
        phase=torch.tensor([capture.SUPPORTED]),
        **guidance_kwargs,
    )
    near = capture.compute_guidance_velocity(
        staging_error=torch.tensor([[0.1, 0.0, 0.0]]),
        phase=torch.tensor([capture.SUPPORTED]),
        **guidance_kwargs,
    )
    released = capture.compute_guidance_velocity(
        staging_error=torch.zeros(1, 3),
        phase=torch.tensor([capture.RELEASED]),
        **guidance_kwargs,
    )
    captured = capture.compute_guidance_velocity(
        staging_error=torch.zeros(1, 3),
        phase=torch.tensor([capture.CAPTURED]),
        **guidance_kwargs,
    )
    assert torch.allclose(far, torch.tensor([[2.0, 0.0, 0.0]]))
    assert torch.allclose(near, torch.tensor([[0.1, 0.0, 0.0]]))
    assert torch.allclose(released, torch.tensor([[0.0, 0.0, 0.225]]))
    assert torch.allclose(captured, torch.zeros_like(captured))

    reward_kwargs = {
        "formation_error": torch.zeros(1, 4, 3),
        "net_up": torch.ones(1, 1),
        "attachment_error": torch.zeros(1, 1),
        "virtual_edge_error": torch.zeros(1, 1),
        "residual_velocity": torch.zeros(1, 4, 3),
        "action_smoothness": torch.zeros(1, 1),
        "progress_weight": 8.0,
        "progress_clip": 0.05,
        "velocity_weight": 0.5,
        "formation_weight": 0.5,
        "tilt_weight": 0.5,
        "connection_weight": 0.1,
        "attachment_error_scale": 0.1,
        "virtual_edge_error_scale": 0.15,
        "residual_weight": 0.02,
        "smoothness_weight": 0.005,
        "time_penalty": 0.01,
    }
    advancing = capture.compute_guided_reward_terms(
        distance=torch.tensor([[9.968]]),
        previous_distance=torch.tensor([[10.0]]),
        net_velocity=far,
        reference_velocity=far,
        **reward_kwargs,
    )["total"]
    hovering = capture.compute_guided_reward_terms(
        distance=torch.tensor([[10.0]]),
        previous_distance=torch.tensor([[10.0]]),
        net_velocity=torch.zeros_like(far),
        reference_velocity=far,
        **reward_kwargs,
    )["total"]
    assert advancing.item() > hovering.item()


def test_capture_geometry_and_transitions():
    assert not capture.capture_failures_enabled("approach")
    assert capture.capture_failures_enabled("near_capture")
    assert capture.capture_failures_enabled("full_capture")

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

    equilibrium_gap = capture.loaded_equilibrium_gap(
        target_mass=0.05,
        gravity=-9.81,
        rest_offset=0.15,
        stiffness=8.0,
    )
    assert abs(equilibrium_gap - 0.0886875) < 1.0e-7
    equilibrium_force = capture.compute_capture_proxy_force(
        support_pos=torch.zeros(1, 3),
        support_vel=torch.zeros(1, 3),
        target_pos=torch.tensor([[0.0, 0.0, equilibrium_gap]]),
        target_vel=torch.zeros(1, 3),
        net_normal=torch.tensor([[0.0, 0.0, 1.0]]),
        rest_offset=0.15,
        stiffness=8.0,
        damping=1.0,
        max_force=1.5,
    )
    assert torch.allclose(
        equilibrium_force[:, 2], torch.tensor([0.05 * 9.81]), atol=1.0e-6
    )


def test_episode_mixture_and_capture_reward():
    variants = capture.episode_variant_from_uniform(
        torch.tensor([0.05, 0.15, 0.35, 0.95]),
        near_probability=0.20,
        captured_probability=0.10,
    )
    assert variants.tolist() == [
        capture.CAPTURED_VARIANT,
        capture.NEAR_VARIANT,
        capture.PRIMARY_VARIANT,
        capture.PRIMARY_VARIANT,
    ]

    phase_kwargs = {
        "planar_error": torch.zeros(1, 1),
        "relative_speed": torch.zeros(1, 1),
        "entry_gap": torch.tensor([[0.38]]),
        "rest_offset": 0.0886875,
        "planar_weight": 2.0,
        "gap_weight": 2.0,
        "relative_speed_weight": 1.0,
    }
    released = capture.compute_capture_phase_reward_terms(
        phase=torch.tensor([capture.RELEASED]),
        normal_gap=torch.tensor([[0.38]]),
        **phase_kwargs,
    )["total"]
    captured = capture.compute_capture_phase_reward_terms(
        phase=torch.tensor([capture.CAPTURED]),
        normal_gap=torch.tensor([[0.0886875]]),
        **phase_kwargs,
    )["total"]
    assert released.item() == 0.0
    assert captured.item() == 0.0
    waiting_return = -0.01 * 125
    completed_return = -0.01 * 125 + 10.0 + 30.0
    assert completed_return > waiting_return


def test_performance_curriculum():
    stages = [
        {
            "name": "approach",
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
    second = manager.record_evaluation({"success_rate": 0.9})
    assert second.kind == "none"
    assert second.consecutive_passes == 2
    decision = manager.record_evaluation({"success_rate": 0.9})
    assert decision.kind == "advanced"
    assert decision.consecutive_passes == 3
    assert decision.frames_in_stage == 100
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
    assert decision.eligible
    assert not decision.gate_passed
    assert decision.failed_metrics == ("success_rate=0.1 < min=0.8",)


def test_task_configuration():
    cfg = OmegaConf.load(
        PROJECT_ROOT / "cfg/task/NetCapture/NetCaptureCloth.yaml"
    )
    assert cfg.reward_mode == "capture_v2"
    assert cfg.guidance.enabled
    assert cfg.load_compensation.settle_steps == 120
    assert [stage.name for stage in cfg.curriculum.stages] == [
        "approach",
        "near_capture",
        "full_capture",
    ]
    assert cfg.curriculum.stages[1].captured_mix_probability == 0.20
    assert cfg.curriculum.stages[2].near_mix_probability == 0.20
    assert cfg.curriculum.stages[2].captured_mix_probability == 0.10


def main():
    test_speed_profile()
    test_capture_geometry_and_transitions()
    test_episode_mixture_and_capture_reward()
    test_performance_curriculum()
    test_task_configuration()
    print("PASS: residual guidance, capture rewards, and performance gates")


if __name__ == "__main__":
    main()
