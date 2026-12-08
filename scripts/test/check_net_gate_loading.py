"""Isaac Sim regression for the fixed-clock suspended cargo loading task."""

import argparse
import csv
import json
from pathlib import Path
import sys
import traceback

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_net_gate import evaluation_config
from omni_drones import init_simulation_app


@torch.inference_mode()
def check(env, args, writer=None):
    report = {"case": args.case, "num_envs": env.num_envs}
    for _ in range(4):
        state = env.reset()
        assert not env.released.any() and not env.loaded_at.any()
        torch.testing.assert_close(
            env.ball_position, env.ball_initial - env.envs_positions, atol=2e-5, rtol=0
        )
        torch.testing.assert_close(
            env.cable_force[:, 2], torch.full_like(env.load_speed, 0.04 * 9.81), atol=4e-5, rtol=0
        )
        state["agents", "action"] = env.action_spec.zero()
        state = env.step(state)["next"]
        assert not state["done"].any()
    if args.case == "missed":
        env.ball_initial[:, 1] += 0.8
        env.anchor[:, 1] += 0.8
    elif args.case == "early":
        env.release_index = 1

    if args.case == "ball_gate":
        from omni_drones.envs.transport.gate_geometry import gate_sweep

        # Both endpoint frames are clear. Only the independent sphere crosses a post.
        lower = torch.tensor([[[-0.9, -0.3, 2.5], [-2.13, 2.02, 2.5]]], device=env.device)
        upper = torch.tensor([[[0.9, 0.3, 3.0], [-1.87, 2.28, 2.76]]], device=env.device)
        next_lower, next_upper = lower.clone(), upper.clone()
        next_lower[:, -1, 0] += 4
        next_upper[:, -1, 0] += 4
        post = env.posts[0, 1, 0]
        hit, _, _, _ = gate_sweep(
            lower, upper, next_lower, next_upper, post, env.post_radius, env.post_height
        )
        assert hit.all()
        airframes, _, _, _ = gate_sweep(
            lower[:, :1],
            upper[:, :1],
            next_lower[:, :1],
            next_upper[:, :1],
            post,
            env.post_radius,
            env.post_height,
        )
        assert not airframes.any()
        report["ball_only_swept_collision"] = True
        return report

    state = env.reset()
    if writer is not None:
        from net_gate_video import annotate_loading, follow_net_camera

        def write_frame(step, refresh=False):
            follow_net_camera(env)
            env.group.update_visual_grid(env.debug_draw)
            env.sim.render()
            if refresh:
                env.sim.render()
            writer.append_data(annotate_loading(env.render("rgb_array").copy(), env, step))

        env.enable_render(False)
        write_frame(0, refresh=True)
    samples = []
    release_error = None
    dropped_injection = False
    reaction_error = 0.0
    narrow_exit = None
    stage = env.max_episode_length
    for _ in range(stage):
        releasing = not env.released[0].item() and env.progress_buf[0].item() == env.release_index
        if releasing:
            before_position, before_rotation = env.ball.get_world_poses()
            before_velocity = env.ball.get_velocities()
            assert before_velocity.norm(dim=-1).amax() < 0.01
            state["agents", "action"] = env.action_spec.zero()
            env._pre_sim_step(state)
            after_position, after_rotation = env.ball.get_world_poses()
            after_velocity = env.ball.get_velocities()
            release_error = max(
                (after_position - before_position).abs().amax().item(),
                (after_rotation - before_rotation).abs().amax().item(),
                (after_velocity - before_velocity).abs().amax().item(),
            )
            assert release_error < 1e-6 and env.cable_force.abs().amax() == 0
        if args.case == "dropped" and env.loaded_at.any() and not dropped_injection:
            # External disturbance for a deterministic loss-of-load case.
            velocity = env.ball.get_velocities()
            velocity[:, 1] = 3.0
            env.ball.set_velocities(velocity)
            dropped_injection = True
        state["agents", "action"] = env.action_spec.zero()
        state = env.step(state)["next"]
        if writer is not None and (env.progress_buf[0].item() % 2 == 0 or state["done"].all()):
            write_frame(int(env.progress_buf[0].item()))
        reaction_error = max(
            reaction_error, (env.reaction.sum(1) + env.support_force).abs().amax().item()
        )
        if narrow_exit is None and env.next_gate[0] >= 1:
            narrow_exit = {
                "step": env.progress_buf[0].item(),
                "net_x": env.net_center[0, 0].item(),
                "net_z": env.net_center[0, 2].item(),
            }
        samples.append(
            [
                env.progress_buf[0].item(),
                *env.net_center[0].tolist(),
                *env.ball_position[0].tolist(),
                env.forward_speed[0].item(),
                env.support_force[0, 2].item(),
                env.cable_force[0, 2].item(),
                env.attachment_error[0].item(),
                env.separation[0].item(),
                env.released[0].item(),
                env.loaded_at[0].item(),
                env.settled_at[0].item(),
            ]
        )
        if state["done"].all():
            break
    assert state["done"].all()
    flag = {
        "success": "stage_success",
        "missed": "missed",
        "dropped": "dropped",
        "early": "premature_release",
    }[args.case]
    assert state["stats", flag].all(), state["stats"].to_dict()
    assert release_error is not None and reaction_error < 1e-5
    with (args.output / f"{args.case}_{args.envs}env_trace.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "step",
                "net_x",
                "net_y",
                "net_z",
                "ball_x",
                "ball_y",
                "ball_z",
                "net_vx",
                "support_z",
                "cable_z",
                "attachment",
                "surface_separation",
                "released",
                "loaded_at",
                "settled_at",
            )
        )
        writer.writerows(samples)
    report.update(
        release_state_max_error=release_error,
        reaction_balance_max_error_n=reaction_error,
        narrow_exit=narrow_exit,
        final={key: value.flatten().tolist() for key, value in state["stats"].items()},
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--video", action="store_true")
    parser.add_argument(
        "--case", choices=("success", "missed", "dropped", "early", "ball_gate"), default="success"
    )
    args = parser.parse_args()
    if args.video and (args.envs != 1 or args.case == "ball_gate"):
        parser.error("--video requires one environment and a simulated flight case")
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = evaluation_config(args.envs, args.video, "NetGateLoading")
    app = init_simulation_app(cfg)
    try:
        from omni_drones.envs.transport.net_gate_loading import NetGateLoading

        env = NetGateLoading(cfg, True).train()
        env.set_seed(61)
        if args.video:
            import imageio.v2 as imageio

            with imageio.get_writer(
                args.output / f"{args.case}.mp4", fps=1 / (2 * env.dt)
            ) as writer:
                report = check(env, args, writer)
        else:
            report = check(env, args)
        (args.output / f"{args.case}_{args.envs}env.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print("PASS " + json.dumps(report), flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
