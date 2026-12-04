"""Check actual resets and controlled multi-gate formation edge cases in Isaac Sim."""

import argparse
import json
import traceback

import torch

from check_net_gate import check_reset, evaluation_config, init_simulation_app


@torch.inference_mode()
def check_formation(env):
    nodes, _, ropes, rotation = env._link_poses()
    lower, upper = env._bounds(env.hover_position, nodes, ropes, rotation)
    slot = env.central_env_idx.item()
    origin = lower[slot].clone(), upper[slot].clone()
    cases = {}

    def frame(gate, x, scale):
        lower, upper = (v.clone() for v in origin)
        center = (lower[:, 1] + upper[:, 1]) / 2
        offset = center * (scale - 1)
        lower[:, 1] += offset
        upper[:, 1] += offset
        location = env.gates[gate]
        shift = lower.new_tensor([location[0].item() + x, location[1].item(), 0])
        return tuple((value + shift).expand(env.num_envs, -1, -1) for value in (lower, upper))

    def run(name, gate, scale, expected, side_component=None):
        env.reset()
        env.next_gate.fill_(gate)
        env.formation_ok[:, :gate] = True
        before = frame(gate, -2, scale)
        if side_component is not None:
            before = tuple(bound.clone() for bound in before)
            after = tuple(bound.clone() for bound in frame(gate, 2, scale))
            side = env.gates[gate, 1] + env.posts[0, gate, 0, 1]
            for bounds in (before, after):
                offset = (
                    side - (bounds[0][:, side_component, 1] + bounds[1][:, side_component, 1]) / 2
                )
                for bound in bounds:
                    bound[:, side_component, 1] += offset
            env.previous_min, env.previous_max = before
            env.current_min, env.current_max = before
            env._update_gate_progress()
            assert not env.contact.any()
            env.current_min, env.current_max = after
            env._update_gate_progress()
        else:
            env.previous_min, env.previous_max = before
            env.current_min, env.current_max = before
            for _ in range(env.cfg.task.hold_steps):
                env._update_gate_progress()
            env.current_min, env.current_max = frame(gate, 2, scale)
            env._update_gate_progress()
        observed = [
            env.next_gate[0].item(),
            env.failed_gate[0].item(),
            bool(env.contact[0]),
            bool(env.formation_ok[0, gate]),
        ]
        assert observed == expected, (name, observed, expected, env.extent[0].tolist())
        if gate == 2 and observed[0] == 3:
            env.net_center[:, 0] = env.cfg.task.finish_x
            stats = env._compute_reward_and_done()["stats"]
            assert stats["stage_success"][0, 0] == 1
            assert bool(stats["complete_success"][0, 0]) == expected[-1]
        cases[name] = {
            "gate": gate + 1,
            "expected": expected,
            "actual": observed,
            "width_m": env.extent[0, 1].item(),
            "min_clearance_m": env.clearance[0, gate].item(),
        }

    run("expanded through first", 0, 1, [1, 0, False, True])
    run("expanded touches narrow gate", 1, 1, [1, 2, True, False])
    run("compressed through second", 1, 0.55, [2, 0, False, True])
    run("re-expanded through third", 2, 1, [3, 0, False, True])
    run("route passes without re-expansion", 2, 0.55, [3, 0, False, False])
    run(
        "net sweep with clear airframes", 1, 0.55, [1, 2, True, False], 4 + 4 * env.group.rope_links
    )
    if env.cargo_mass:
        run("ball sweep with clear airframes", 1, 0.55, [1, 2, True, False], -1)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="NetGateFormation")
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--resets", type=int, default=10)
    args = parser.parse_args()
    cfg = evaluation_config(args.envs, False, args.task)
    app = init_simulation_app(cfg)
    try:
        from omni_drones.envs.transport.net_gate_formation import NetGateFormation

        env = NetGateFormation(cfg, True).eval()
        env.set_seed(551)
        cases = check_formation(env)
        reset = check_reset(env, args.resets)
        print(
            "PASS",
            json.dumps({"task": args.task, "envs": args.envs, "cases": cases, "reset": reset}),
            flush=True,
        )
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
