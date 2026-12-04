"""Exercise multi-gate ordering and repeatable resets in Isaac Sim."""

import argparse
import json
import traceback

import torch

from check_net_gate import check_reset, evaluation_config, init_simulation_app


def check_course(env):
    origin = env.previous_min[:1].clone(), env.previous_max[:1].clone()
    first_x, first_y = env.gates[0].tolist()
    second_x, second_y = env.gates[1].tolist()
    edge = 4 + 4 * env.group.rope_links

    def place(x, y, z=0):
        shift = origin[0].new_tensor([x, y, z])
        return tuple(bound + shift for bound in origin)

    results = {}

    def step(name, before, after, expected, passed=0):
        env.next_gate.fill_(passed)
        env.failed_gate.zero_()
        env.contact.zero_()
        env.invalid.zero_()
        env.reset_pending.zero_()
        env.previous_min, env.previous_max = [
            value.expand(env.num_envs, -1, -1) for value in before
        ]
        env.current_min, env.current_max = [value.expand(env.num_envs, -1, -1) for value in after]
        env._update_gate_progress()
        actual = [
            env.next_gate[0].item(),
            env.failed_gate[0].item(),
            bool(env.contact[0].item()),
            bool(env.invalid[0].item()),
        ]
        assert actual == expected, (name, expected, actual)
        results[name] = {"expected": expected, "actual": actual}

    step(
        "first gate", place(first_x - 2, first_y), place(first_x + 2, first_y), [1, 0, False, False]
    )
    step(
        "second gate",
        place(second_x - 2, second_y),
        place(second_x + 2, second_y),
        [2, 0, False, False],
        1,
    )
    if env.num_gates == 3:
        third_x, third_y = env.gates[2].tolist()
        step(
            "third gate",
            place(third_x - 2, third_y),
            place(third_x + 2, third_y),
            [3, 0, False, False],
            2,
        )
    assert env.fully_behind.all()
    step(
        "out of order",
        place(second_x - 2, second_y),
        place(second_x + 2, second_y),
        [0, 2, False, True],
    )
    step(
        "first clear, second bypassed",
        place(second_x - 2, second_y + 5),
        place(second_x + 2, second_y + 5),
        [1, 2, False, True],
        1,
    )
    step(
        "above gate",
        place(first_x - 2, first_y, 4),
        place(first_x + 2, first_y, 4),
        [0, 1, False, True],
    )
    for component, index in (
        ("net", edge),
        ("tether", 4),
        *(([("ball", -1)]) if env.cargo_mass else []),
    ):
        before = place(second_x - 2, second_y)
        after = place(second_x + 2, second_y)
        shift = (
            second_y
            + env.post_centers_y[1]
            - (after[0][0, index, 1] + after[1][0, index, 1]).item() / 2
        )
        for bound in (*before, *after):
            bound[0, index, 1] += shift
        step(f"{component} clear before", before, before, [1, 0, False, False], 1)
        step(f"{component} clear after in isolation", after, after, [2, 0, False, False], 1)
        step(f"{component} sweeps post while team finishes", before, after, [1, 2, True, False], 1)
    before = place(first_x - 2, first_y)
    after = place(first_x + 2, first_y)
    for bounds, previous in zip(after, before):
        bounds[0, edge] = previous[0, edge]
    step("net tail remains before gate", before, after, [0, 0, False, False])
    return results


@torch.inference_mode()
def check_cargo(env):
    import omni.usd
    from pxr import UsdPhysics

    stage = omni.usd.get_context().get_stage()
    node = stage.GetPrimAtPath(f"{env.template_env_ns}/{env.group.name}_0/net/node_2_2")
    mass = UsdPhysics.MassAPI(node)
    assert abs(mass.GetMassAttr().Get() - (env.group.node_mass + env.cargo_mass)) < 1e-6
    assert all(inertia > 0 for inertia in mass.GetDiagonalInertiaAttr().Get())
    articulation = env.group.net_articulation_view
    link_index = articulation.body_names.index("node_2_2")
    physics_mass = articulation.get_body_masses()[..., link_index]
    torch.testing.assert_close(
        physics_mass, torch.full_like(physics_mass, mass.GetMassAttr().Get())
    )
    reference = None
    max_penetration = 0.0
    minimum_floor_clearance = float("inf")
    for _ in range(4):
        state = env.reset()
        nodes, _, _, _ = env._link_poses()
        offset = env.cargo_pos - nodes[:, env.cargo_node]
        if reference is None:
            reference = offset.clone()
        assert (offset - reference).norm(dim=-1).max() < 0.01
        for step in range(64):
            state["agents", "action"] = torch.zeros_like(env.last_action)
            state = env.step(state)["next"]
            nodes, _, _, _ = env._link_poses()
            separation = (env.cargo_pos - nodes[:, env.cargo_node]).norm(dim=-1)
            assert (separation - env.cargo_offset).abs().max() < 1e-5
            edge_start = nodes[:, env.net_edges[:, 0]]
            edge_vectors = nodes[:, env.net_edges[:, 1]] - edge_start
            to_ball = env.cargo_pos[:, None] - edge_start
            fraction = (to_ball * edge_vectors).sum(-1) / edge_vectors.square().sum(-1).clamp_min(
                1e-6
            )
            distance = (to_ball - fraction.clamp(0, 1)[..., None] * edge_vectors).norm(dim=-1)
            max_penetration = max(max_penetration, (env.cargo_radius - distance.min().item()))
            minimum_floor_clearance = min(
                minimum_floor_clearance, env.cargo_pos[:, 2].min().item() - env.cargo_radius
            )
            assert env.finite.all() and not state["done"].any(), (
                step + 1,
                state["stats"].to_dict(),
                env.virtual_error.tolist(),
                env.net_speed.tolist(),
                env.drone_speed.tolist(),
            )
    assert max_penetration < 0.022, max_penetration
    assert minimum_floor_clearance > 0.5
    return {
        "authored_node_mass_kg": mass.GetMassAttr().Get(),
        "physics_node_mass_kg": physics_mass[0].item(),
        "sphere_mass_kg": env.cargo_mass,
        "sphere_radius_m": env.cargo_radius,
        "node_offset_m": env.cargo_offset,
        "max_short_rollout_net_centerline_penetration_m": max_penetration,
        "min_floor_clearance_m": minimum_floor_clearance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="NetGateDouble")
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--resets", type=int, default=20)
    args = parser.parse_args()
    cfg = evaluation_config(args.envs, False, args.task)
    app = init_simulation_app(cfg)
    try:
        from omni.isaac.version import get_version
        from omni_drones.envs.transport.net_gate_course import NetGateCourse

        env = NetGateCourse(cfg, headless=True).eval()
        env.set_seed(61)
        print(
            "PASS "
            + json.dumps(
                {
                    "isaac_sim": get_version()[0],
                    "build": get_version()[-1],
                    "task": args.task,
                    "envs": args.envs,
                    "cases": check_course(env),
                    "reset": check_reset(env, args.resets),
                    "cargo": check_cargo(env) if env.cargo_mass else None,
                }
            ),
            flush=True,
        )
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
