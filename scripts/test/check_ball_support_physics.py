"""Verify free fall, support, rebound, and roll-off on stationary PhysX fixtures."""

import csv
import json
from pathlib import Path
import sys
import traceback

import numpy as np

from omni_drones import init_simulation_app


def check(output):
    from omni.isaac.core import World
    from omni.isaac.core.materials import PhysicsMaterial
    from omni.isaac.core.objects import DynamicCuboid, DynamicSphere, FixedCuboid
    from omni.isaac.core.prims import RigidPrimView
    from omni.isaac.core.utils.rotations import euler_angles_to_quat
    from omni.isaac.version import get_version
    from pxr import PhysxSchema

    dt = 1 / 120
    radius = 0.13
    mass = 0.04
    gravity = 9.81
    world = World(physics_dt=dt, rendering_dt=dt, stage_units_in_meters=1.0)
    low_bounce = PhysicsMaterial(
        "/World/LowBounce", static_friction=0.3, dynamic_friction=0.2, restitution=0.0
    )
    high_bounce = PhysicsMaterial(
        "/World/HighBounce", static_friction=0.3, dynamic_friction=0.2, restitution=0.8
    )
    balls = {}
    for name, y, angle, surface in (
        ("supported", 0.0, 0.0, low_bounce),
        ("rebound", 3.0, 0.0, high_bounce),
        ("roll_off", 6.0, 0.35, low_bounce),
    ):
        world.scene.add(
            FixedCuboid(
                f"/World/{name}_plate",
                name=f"{name}_plate",
                position=np.array([0.0, y, 0.5]),
                orientation=euler_angles_to_quat(np.array([0.0, angle, 0.0])),
                scale=np.array([1.2, 1.2, 0.1]),
                physics_material=surface,
            )
        )
        balls[name] = world.scene.add(
            DynamicSphere(
                f"/World/{name}_ball",
                name=f"{name}_ball",
                position=np.array([0.0, y, 1.1]),
                radius=radius,
                mass=mass,
                physics_material=surface,
            )
        )

    # Both plates have identical stationary vertical spring supports. Applying
    # forces lets the ball and plate exchange contact impulses in PhysX.
    stiffness = 20.0
    damping = 3.5
    plates = {}
    for name, y in (("unloaded_plate", 9.0), ("loaded_plate", 12.0)):
        position = np.array([0.0, y, 0.5])
        plates[name] = world.scene.add(
            DynamicCuboid(
                f"/World/{name}",
                name=name,
                position=position,
                scale=np.array([1.2, 1.2, 0.1]),
                mass=0.10,
                physics_material=low_bounce,
            )
        )
        plate_prim = world.stage.GetPrimAtPath(f"/World/{name}")
        PhysxSchema.PhysxRigidBodyAPI.Apply(plate_prim).CreateSleepThresholdAttr(0.0)
    balls["compliant_support"] = world.scene.add(
        DynamicSphere(
            "/World/compliant_ball",
            name="compliant_ball",
            position=np.array([0.0, 12.0, 1.1]),
            radius=radius,
            mass=mass,
            physics_material=low_bounce,
        )
    )
    ball_prim = world.stage.GetPrimAtPath("/World/compliant_ball")
    PhysxSchema.PhysxRigidBodyAPI.Apply(ball_prim).CreateSleepThresholdAttr(0.0)

    world.reset()
    plate_view = RigidPrimView("/World/.*loaded_plate", reset_xform_properties=False)
    plate_view.initialize()
    fixtures = {**balls, **plates}
    samples = {name: [] for name in fixtures}
    for _ in range(360):
        position, _ = plate_view.get_world_poses()
        velocity = plate_view.get_linear_velocities()
        forces = np.zeros_like(velocity)
        forces[:, 2] = stiffness * (0.5 - position[:, 2]) - damping * velocity[:, 2]
        plate_view.apply_forces(forces)
        world.step(render=False)
        for name, fixture in fixtures.items():
            position, _ = fixture.get_world_pose()
            samples[name].append(np.concatenate((position, fixture.get_linear_velocity())))

    support = np.asarray(samples["supported"])
    rebound = np.asarray(samples["rebound"])
    roll = np.asarray(samples["roll_off"])
    # From m*dv/dt = support - mg, estimate average vertical reaction at rest.
    reaction = mass * (gravity + (support[-1, 5] - support[-61, 5]) / (60 * dt))
    minimum_ball_height = support[:, 2].min()
    upward_rebound_speed = rebound[:, 5].max()
    free_fall_acceleration = (support[12, 5] - support[2, 5]) / (10 * dt)
    roll_below_plate = np.flatnonzero((roll[:, 0] > 0.6) & (roll[:, 2] < 0.4))
    unloaded = np.asarray(samples["unloaded_plate"])
    loaded = np.asarray(samples["loaded_plate"])
    compliant_ball = np.asarray(samples["compliant_support"])
    deflection = float(np.mean(unloaded[-60:, 2] - loaded[-60:, 2]))
    ball_gap = compliant_ball[:, 2] - loaded[:, 2] - 0.05 - radius
    estimated_force = stiffness * deflection
    result = {
        "isaac_version": get_version()[0],
        "isaac_build": get_version()[-1],
        "mass_kg": mass,
        "radius_m": radius,
        "physics_step_s": dt,
        "free_fall_acceleration_m_s2": float(free_fall_acceleration),
        "settled_ball_center_height_m": float(support[-1, 2]),
        "peak_flat_plate_penetration_m": float(max(0, 0.55 + radius - minimum_ball_height)),
        "mean_inferred_resting_reaction_N": float(reaction),
        "peak_upward_rebound_speed_m_s": float(upward_rebound_speed),
        "roll_off_time_s": (int(roll_below_plate[0]) + 1) * dt if len(roll_below_plate) else None,
        "compliant_plate_stiffness_N_m": stiffness,
        "extra_plate_deflection_m": deflection,
        "expected_extra_plate_deflection_m": mass * gravity / stiffness,
        "plate_load_inferred_from_deflection_N": estimated_force,
        "peak_compliant_plate_penetration_m": float(max(0, -ball_gap.min())),
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("fixture", "time_s", "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s"))
        for name, values in samples.items():
            writer.writerows((name, (i + 1) * dt, *sample) for i, sample in enumerate(values))
    checks = {
        "free fall": bool(abs(free_fall_acceleration + gravity) < 0.15),
        "support": bool(abs(support[-1, 2] - (0.55 + radius)) < 0.01),
        "resting reaction": bool(abs(reaction - mass * gravity) < 0.01),
        "rebound": bool(upward_rebound_speed > 0.5),
        "roll off": bool(len(roll_below_plate)),
        "compliant plate carries ball weight": abs(estimated_force - mass * gravity) < 0.02,
        "ball remains on compliant plate": bool(np.abs(ball_gap[-60:]).max() < 0.01),
    }
    report = {"checks": checks, **result}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return all(checks.values())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python scripts/test/check_ball_support_physics.py OUTPUT_DIRECTORY"
        )
    destination = Path(sys.argv[1])
    sys.argv = sys.argv[:1]
    app = init_simulation_app({"headless": True, "record_video": False})
    try:
        passed = check(destination)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        app.close()
        raise
    print(
        "PASS stationary ball fixtures" if passed else "FAIL stationary ball fixtures", flush=True
    )
    app.close()
    sys.exit(0 if passed else 1)
