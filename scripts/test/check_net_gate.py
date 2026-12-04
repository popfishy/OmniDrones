"""Check real NetGate resets and gate outcomes in a headless Isaac Sim process."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_net_gate import evaluation_config
from omni_drones import init_simulation_app


def check_geometry(env):
    from omni_drones.envs.transport.gate_geometry import gate_transition

    lower, upper = env.previous_min[:1].clone(), env.previous_max[:1].clone()

    def translate(bound, x=0.0, y=0.0, z=0.0):
        return bound + bound.new_tensor([x, y, z])

    start_min, start_max = translate(lower, x=-4.0), translate(upper, x=-4.0)
    finish_min, finish_max = translate(lower, x=4.0), translate(upper, x=4.0)
    net_edge = 4 + 4 * env.group.rope_links

    def assert_case(name, before_min, before_max, after_min, after_max, wants):
        contact, invalid, behind = gate_transition(
            before_min,
            before_max,
            after_min,
            after_max,
            env.post_y,
            env.post_radius,
            env.post_height,
        )
        actual = (bool(contact.item()), bool(invalid.item()), bool(behind.item()))
        assert actual == wants, (name, actual, wants)
        env.contact.fill_(actual[0])
        env.invalid.fill_(actual[1])
        env.fully_behind = behind.expand(env.num_envs)
        env.current_min = after_min.expand(env.num_envs, -1, -1)
        env.current_max = after_max.expand(env.num_envs, -1, -1)
        env.net_center = env.hover_position.mean(1).clone()
        env.net_center[:, 0] = 4
        env.finite = torch.ones_like(env.contact)
        for name_to_clear in ("attachment_error", "virtual_error", "net_speed", "drone_speed"):
            setattr(env, name_to_clear, torch.zeros_like(env.previous_x))
        result = env._compute_reward_and_done()
        return {
            key: bool(result["stats", key][0].item())
            for key in ("stage_success", "contact", "invalid_crossing", "timeout")
        }

    cases = {}
    cases["full pass"] = assert_case(
        "full pass", start_min, start_max, finish_min, finish_max, (False, False, True)
    )
    assert cases["full pass"]["stage_success"]

    shifted_edge_min, shifted_edge_max = finish_min.clone(), finish_max.clone()
    shifted_edge_min[:, net_edge] = lower.new_tensor([-0.15, 2.95, 2.8])
    shifted_edge_max[:, net_edge] = upper.new_tensor([0.15, 3.05, 2.9])
    cases["airframes past, net touches"] = assert_case(
        "airframes past, net touches",
        start_min,
        start_max,
        shifted_edge_min,
        shifted_edge_max,
        (True, True, False),
    )
    assert cases["airframes past, net touches"]["contact"]

    offset = env.post_centers_y[1] - (lower[0, net_edge, 1] + upper[0, net_edge, 1]).item() / 2
    between_min, between_max = start_min.clone(), start_max.clone()
    after_min, after_max = finish_min.clone(), finish_max.clone()
    for bounds in (between_min, between_max, after_min, after_max):
        bounds[:, net_edge, 1] += offset
    for endpoint_min, endpoint_max in ((between_min, between_max), (after_min, after_max)):
        at_endpoint = gate_transition(
            endpoint_min,
            endpoint_max,
            endpoint_min,
            endpoint_max,
            env.post_y,
            env.post_radius,
            env.post_height,
        )
        assert not at_endpoint[0].item()
    cases["between-step contact at finish"] = assert_case(
        "between-step contact at finish",
        between_min,
        between_max,
        after_min,
        after_max,
        (True, True, True),
    )
    assert cases["between-step contact at finish"]["contact"]
    assert not cases["between-step contact at finish"]["stage_success"]

    shifted_edge_min[:, net_edge] = start_min[:, net_edge]
    shifted_edge_max[:, net_edge] = start_max[:, net_edge]
    cases["tail still in front"] = assert_case(
        "tail still in front",
        start_min,
        start_max,
        shifted_edge_min,
        shifted_edge_max,
        (False, False, False),
    )
    assert not cases["tail still in front"]["stage_success"]
    env.progress_buf.fill_(env.max_episode_length)
    assert env._compute_reward_and_done()["truncated"].all()
    env.progress_buf.zero_()

    for name, shift in (("round the post", {"y": 5.0}), ("above the post", {"z": 4.0})):
        cases[name] = assert_case(
            name,
            translate(start_min, **shift),
            translate(start_max, **shift),
            translate(finish_min, **shift),
            translate(finish_max, **shift),
            (False, True, True),
        )
        assert cases[name]["invalid_crossing"] and not cases[name]["stage_success"]
    return cases


@torch.inference_mode()
def check_reset(env, resets):
    peak_relative_error = 0.0
    peak_attachment = 0.0
    peak_reset_attachment = 0.0
    for _ in range(resets):
        state = env.reset()
        assert env.finite.all()
        for positions, template in zip(
            env._relative_positions(),
            (env.template_nodes, env.template_tethers, env.template_drones),
        ):
            error = (positions - template).norm(dim=-1).amax().item()
            peak_relative_error = max(peak_relative_error, error)
        peak_reset_attachment = max(peak_reset_attachment, env.attachment_error.amax().item())
        for _ in range(24):
            state["agents", "action"] = env.action_spec.zero()
            state = env.step(state)["next"]
            assert env.finite.all() and not state["done"].any()
            peak_attachment = max(peak_attachment, env.attachment_error.amax().item())
    assert peak_relative_error < 0.02, peak_relative_error
    assert peak_attachment < env.cfg.task.max_attachment_error, peak_attachment
    return {
        "resets_per_environment": resets,
        "steps_per_short_episode": 24,
        "max_reset_relative_pose_error_m": peak_relative_error,
        "max_reset_attachment_m": peak_reset_attachment,
        "max_short_rollout_attachment_m": peak_attachment,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--resets", type=int, default=10)
    args = parser.parse_args()
    cfg = evaluation_config(args.envs, video=False)
    app = init_simulation_app(cfg)
    try:
        from omni.isaac.version import get_version
        from omni_drones.envs.transport.net_gate import NetGate

        env = NetGate(cfg, headless=True).eval()
        env.set_seed(19)
        geometry = check_geometry(env)
        reset = check_reset(env, args.resets)
        print(
            "PASS "
            + json.dumps(
                {
                    "isaac_sim": get_version()[0],
                    "envs": args.envs,
                    "geometry": geometry,
                    "reset": reset,
                }
            ),
            flush=True,
        )
    finally:
        app.close()


if __name__ == "__main__":
    main()
