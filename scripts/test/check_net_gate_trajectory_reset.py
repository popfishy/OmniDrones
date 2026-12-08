"""PhysX reset regression for the timed four-drone net course."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_net_gate import evaluation_config
from omni_drones import init_simulation_app


@torch.inference_mode()
def check(env):
    env.fixed_starts = env.gates.new_tensor([
        [-15.0 - 0.02 * i, 0.03 * i] for i in range(env.num_envs)
    ])
    reference = None
    measured = []
    for _ in range(3):
        state = env.reset()
        nodes, _, ropes, _ = env._link_poses()
        drones = env.drone.get_state()[..., :3]
        actual = [nodes.clone(), ropes.clone(), drones.clone(), env.net_center.clone(), env.net_velocity.clone()]
        if reference is None:
            reference = actual
        differences = [float((last - first).abs().max()) for last, first in zip(actual, reference)]
        measured.append(differences)
        assert max(differences[:4]) < 0.008 and differences[4] < 0.025, differences
        torch.testing.assert_close(env.net_center, nodes.mean(1))
        torch.testing.assert_close(env.net_center[:, :2], env.fixed_starts, atol=0.004, rtol=0)
        assert not any((env.next_gate.any(), env.samples.any(), env.contact.any(), env.invalid.any()))
        assert env.clearance.isinf().all() and env.net_acceleration.eq(0).all()
        if env.generated:
            assert env.bank_counts.eq(0).all() and env.recovery_step.eq(0).all()
            assert env.curvature_histogram.eq(0).all() and env.actual_peak_speed.eq(0).all()
        if hasattr(env, 'vertical_metrics'):
            assert env.longest.eq(0).all() and env.pose_counts.eq(0).all()
        for _ in range(72):
            state["agents", "action"] = env.action_spec.zero()
            state = env.step(state)["next"]
            assert not state["done"].any()
    if env.num_envs > 1:
        other_progress = env.progress_buf[1:].clone()
        selector = torch.arange(env.num_envs, device=env.device) == 0
        request = state.clone(False).set("_reset", selector[:, None])
        env.reset(request)
        assert env.progress_buf[0] == 0
        torch.testing.assert_close(env.progress_buf[1:], other_progress)
        assert not env.next_gate.any() and not env.contact.any()
        assert env.net_acceleration[0].eq(0).all()
        torch.testing.assert_close(env.net_center[0], reference[3][0], atol=0.008, rtol=0)
    return {"num_envs": env.num_envs, "payload_kg": env.cargo_mass,
            "max_abs_diff_per_reset_nodes_ropes_drones_center_velocity": measured,
            "partial_reset_checked": env.num_envs > 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--loaded", action="store_true")
    parser.add_argument("--maneuver", action="store_true")
    parser.add_argument("--vertical", action="store_true")
    from run_net_gate_vertical import PROFILES, profile_overrides

    parser.add_argument("--profile", choices=PROFILES, help="select a vertical trajectory preset")
    args = parser.parse_args()
    if args.profile and not args.vertical:
        parser.error("--profile requires --vertical")
    task = "NetGateTrajectory" + ("Vertical" if args.vertical else "Maneuver" if args.maneuver else "") + ("Loaded" if args.loaded else "")
    overrides = [f"task.{item}" for item in profile_overrides(args.profile)] if args.profile else []
    cfg = evaluation_config(args.envs, False, task, task_overrides=overrides)
    app = init_simulation_app(cfg)
    try:
        from omni_drones.envs.isaac_env import IsaacEnv

        env = IsaacEnv.REGISTRY[cfg.task.name](cfg, headless=True).eval()
        result = check(env)
        if args.profile:
            result["profile"] = args.profile
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
