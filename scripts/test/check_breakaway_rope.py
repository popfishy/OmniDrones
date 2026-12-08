"""Independent stationary PhysX ball, tension-only rope model, and support fixtures."""

import argparse
import csv
import json
from pathlib import Path
import traceback

import numpy as np

from omni_drones import init_simulation_app

DT = 1 / 240
MASS = 0.04
RADIUS = 0.13
WEIGHT = MASS * 9.81
THRESHOLD = 0.45
LENGTH = 0.70
STIFFNESS = 60.0
DAMPING = 1.5
INITIAL_HEIGHT = 1.36
ANCHOR_HEIGHT = INITIAL_HEIGHT + LENGTH + WEIGHT / STIFFNESS
CASES = {
    "holds_below": (0.440, 0.0, 0.0),
    "flat_support": (0.460, 0.0, 0.0),
    "rebound": (0.460, 0.0, 0.78),
    "roll_off": (0.460, 0.35, 0.0),
    "lift_from_below": (WEIGHT, 0.0, 0.0),
}


def suspension(position, velocity):
    vector = np.array([0.0, 0.0, ANCHOR_HEIGHT]) - position
    distance = np.linalg.norm(vector)
    direction = vector / max(distance, 1e-9)
    tension = 0.0
    if distance >= LENGTH:
        tension = max(0.0, STIFFNESS * (distance - LENGTH) - DAMPING * np.dot(velocity[:3], direction))
    return tension, direction


def run(output, video):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    from omni.isaac.core import World
    from omni.isaac.core.materials import PhysicsMaterial
    from omni.isaac.core.objects import DynamicSphere, FixedCuboid
    from omni.isaac.core.prims import RigidPrimView
    from omni.isaac.core.utils.rotations import euler_angles_to_quat
    from omni.isaac.core.utils.viewports import set_camera_view
    from omni.isaac.version import get_version
    from pxr import Gf, PhysxSchema, UsdGeom

    world = World(physics_dt=DT, rendering_dt=DT, stage_units_in_meters=1.0)
    world.get_physics_context().set_gravity(-9.81)
    world.scene.add_default_ground_plane(z_position=-0.5)
    ball_material = PhysicsMaterial(
        "/World/BallMaterial", static_friction=0.3, dynamic_friction=0.25, restitution=0.0
    )
    materials = {
        bounce: PhysicsMaterial(
            f"/World/PlateMaterial{i}", static_friction=0.35, dynamic_friction=0.28, restitution=bounce
        )
        for i, bounce in enumerate(sorted({config[2] for config in CASES.values()}))
    }
    for material in [ball_material, *materials.values()]:
        PhysxSchema.PhysxMaterialAPI.Apply(material.prim).CreateRestitutionCombineModeAttr("max")
    ball = world.scene.add(DynamicSphere(
        "/World/Ball", name="ball", position=np.array([0, 0, INITIAL_HEIGHT]),
        radius=RADIUS, mass=MASS, color=np.array([1.0, 0.46, 0.08]), physics_material=ball_material,
    ))
    PhysxSchema.PhysxRigidBodyAPI.Apply(ball.prim).CreateSleepThresholdAttr(0.0)
    fixtures = {}
    for name, (_, angle, bounce) in CASES.items():
        path = f"/World/{name}"
        fixtures[name] = FixedCuboid(
            path, name=name, position=np.array([0.0, 5.0, 0.65]),
            orientation=euler_angles_to_quat(np.array([0.0, angle, 0.0])),
            scale=np.array([0.8, 0.8, 0.10]), color=np.array([0.37, 0.62, 0.76]),
            physics_material=materials[bounce],
        )
    anchor = UsdGeom.Cube.Define(world.stage, "/World/Anchor")
    anchor.CreateSizeAttr(1)
    anchor.AddTranslateOp().Set(Gf.Vec3d(0, 0, ANCHOR_HEIGHT))
    anchor.AddScaleOp().Set(Gf.Vec3f(0.20, 0.16, 0.06))
    anchor.CreateDisplayColorAttr([Gf.Vec3f(0.3, 0.42, 0.55)])
    rope = UsdGeom.Cylinder.Define(world.stage, "/World/Rope")
    rope.CreateRadiusAttr(0.008)
    rope.CreateHeightAttr(1)
    rope.CreateDisplayColorAttr([Gf.Vec3f(0.9, 0.83, 0.50)])
    rope_translate = rope.AddTranslateOp()
    rope_scale = rope.AddScaleOp()
    if video:
        import omni.kit.app

        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("omni.replicator.core", True)
        import omni.replicator.core as rep

        set_camera_view(eye=[3.0, -4.3, 2.25], target=[0.0, 0.0, 1.12])
        render_product = rep.create.render_product("/OmniverseKit_Persp", (768, 544))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb.attach([render_product])

    ball_view = world.scene.add(RigidPrimView(
        "/World/Ball", name="bench_contact", reset_xform_properties=False, track_contact_forces=True,
        contact_filter_prim_paths_expr=[f"/World/{name}" for name in fixtures], max_contact_count=32,
    ))
    world.reset()
    records, summaries = [], []
    for repeat in range(3):
        for name, (load_limit, _, _) in CASES.items():
            # Reset PhysX and the model's break latch before each trial.
            world.reset()
            ball.set_world_pose(position=np.array([0, 0, INITIAL_HEIGHT]), orientation=np.array([1, 0, 0, 0]))
            ball.set_linear_velocity(np.zeros(3))
            ball.set_angular_velocity(np.zeros(3))
            for fixture_name, fixture in fixtures.items():
                y = 0.0 if name == fixture_name else 5.0
                fixture.set_world_pose(position=np.array([0.0, y, 0.65]))
            pos, quat = ball.get_world_pose()
            reset_ok = bool(np.allclose(pos, [0, 0, INITIAL_HEIGHT], atol=1e-6)
                            and np.allclose(quat, [1, 0, 0, 0], atol=1e-6)
                            and np.allclose(ball_view.get_velocities()[0], 0, atol=1e-6))
            released = False
            break_time = contact_time = supported_time = None
            release_error = break_tension = None
            hold_steps = 0
            samples = []
            writer = None
            if video and repeat == 0:
                writer = imageio.get_writer(output / f"{name}.mp4", fps=30, macro_block_size=None)
            try:
                for step in range(841):
                    if step == 0:
                        if writer:
                            rope.MakeVisible()
                            height = ANCHOR_HEIGHT - pos[2] - RADIUS
                            rope_translate.Set(Gf.Vec3d(0, 0, ANCHOR_HEIGHT - height / 2))
                            rope_scale.Set(Gf.Vec3d(1, 1, height))
                            world.render()
                            frame = rgb.get_data()
                            if frame.ndim == 3:
                                writer.append_data(np.ascontiguousarray(frame[:, :, :3]))
                        continue
                    t = (step - 1) * DT
                    pos, rot = ball.get_world_pose()
                    velocity = ball_view.get_velocities()[0]
                    if name == "lift_from_below":
                        plate_z = 0.65 + 0.552 * np.clip((t - 0.5) / 1.3, 0, 1)
                        fixtures[name].set_world_pose(position=np.array([0, 0, plate_z]))
                    load = min(load_limit - WEIGHT, max(0.0, t - 0.50) * 0.045)
                    if released:
                        load = 0.0
                    tension, direction = suspension(pos, velocity)
                    candidate = 0.0 if released else tension
                    if not released and candidate > THRESHOLD:
                        released = True
                        break_time, break_tension = t, candidate
                        load = 0.0
                        after_pos, after_rot = ball.get_world_pose()
                        after_velocity = ball_view.get_velocities()[0]
                        release_error = max(np.abs(after_pos - pos).max(), np.abs(after_rot - rot).max(),
                                            np.abs(after_velocity - velocity).max())
                    applied = 0.0 if released else candidate
                    force = applied * direction + np.array([0.0, 0.0, -load])
                    ball_view.apply_forces(np.asarray([force], dtype=np.float32))
                    world.step(render=False)
                    after_pos, after_rot = ball.get_world_pose()
                    v = ball_view.get_velocities()[0]
                    fixture_reactions = ball_view.get_contact_force_matrix(dt=DT)[0]
                    reaction = fixture_reactions.sum(axis=0)
                    if np.linalg.norm(reaction) > 0.025 and contact_time is None:
                        contact_time = t + DT
                    steady = abs(reaction[2] - WEIGHT) < 0.04 and np.linalg.norm(v[:3]) < 0.035
                    hold_steps = hold_steps + 1 if steady else 0
                    if hold_steps == 24 and supported_time is None:
                        supported_time = t + DT
                    samples.append([
                        name, repeat, step, t, int(released), candidate, applied, load,
                        *pos, *rot, *velocity, *after_pos, *after_rot, *v, *reaction,
                    ])
                    if writer and step % 8 == 0:
                        if released:
                            rope.MakeInvisible()
                            rope_translate.Set(Gf.Vec3d(0, 0, -2.0))
                        else:
                            rope.MakeVisible()
                            height = ANCHOR_HEIGHT - after_pos[2] - RADIUS
                            rope_translate.Set(Gf.Vec3d(0, 0, ANCHOR_HEIGHT - height / 2))
                            rope_scale.Set(Gf.Vec3f(1, 1, height))
                        world.render()
                        frame = rgb.get_data()
                        if frame.ndim != 3:
                            continue
                        image = Image.fromarray(frame[:, :, :3])
                        draw = ImageDraw.Draw(image)
                        draw.rectangle((12, 12, 302, 73), fill=(16, 23, 32))
                        draw.text((22, 17), f"{name.replace('_', ' ').title()}   |   {step * DT:5.2f} s", fill="white")
                        text = f"Tension {applied:.3f} N   |   Reaction {reaction[2]:.3f} N"
                        draw.text((22, 34), text, fill=(118, 225, 207))
                        if break_time is not None:
                            draw.text((22, 51), f"Broken at {break_time:.3f} s   |   {break_tension:.4f} N", fill=(255, 178, 97))
                        writer.append_data(np.asarray(image))
            finally:
                if writer:
                    writer.close()
            values = np.asarray([sample[3:8] for sample in samples])
            t, _, _, applied, _ = values.T
            reactions = np.asarray([sample[-3:] for sample in samples])
            positions = np.asarray([sample[21:24] for sample in samples])
            speeds = np.asarray([sample[28:31] for sample in samples])
            static_tension = float(applied[(t > 0.15) & (t < 0.45)].mean())
            contact = t >= contact_time if contact_time is not None else np.zeros(len(t), bool)
            fell_off = (positions[:, 0] > 0.5) & (positions[:, 2] < 0.62) & (reactions[:, 2] < 0.025)
            after_break = (t >= break_time + 0.04) & (t <= break_time + 0.12) if released else np.zeros(len(t), bool)
            free_fall = float(np.polyfit(t[after_break], speeds[after_break, 2], 1)[0]) if after_break.any() else None
            tests = {"reset": reset_ok, "static_weight": abs(static_tension - WEIGHT) < 0.005}
            if name == "holds_below":
                tests["retained_at_0_44_N"] = bool(not released and 0.437 < applied.max() < THRESHOLD and contact_time is None)
            if name == "lift_from_below":
                tests["contact_unloads_rope"] = bool(not released and contact_time is not None
                    and np.mean(applied[-60:]) < 0.04 and np.mean(reactions[-60:, 2]) > 0.35)
            if name in {"flat_support", "rebound", "roll_off"}:
                tests["breaks_above_threshold"] = bool(released and THRESHOLD < break_tension < 0.46 and release_error < 1e-6)
                tests["gravity_after_break"] = free_fall is not None and abs(free_fall + 9.81) < 0.10
                tests["contact_after_break"] = bool(contact_time is not None and released and contact_time > break_time)
            if name == "flat_support":
                tests["stable_support_at_weight"] = bool(supported_time is not None and abs(reactions[-60:, 2].mean() - WEIGHT) < 0.025)
            if name == "rebound":
                tests["upward_rebound"] = bool(contact.any() and speeds[contact, 2].max() > 0.5)
            if name == "roll_off":
                tests["rolls_off_fixture"] = bool(fell_off.any())
            summaries.append(dict(
                case=name, repeat=repeat, checks=tests, break_time_s=break_time, break_tension_N=break_tension,
                last_cable_force_N=float(applied[-1]), static_tension_N=static_tension,
                peak_intact_tension_N=float(applied.max()), release_state_max_error=(float(release_error) if released else None),
                first_contact_time_s=contact_time, stable_support_time_s=supported_time,
                sustained_fixture_reaction_N=float(reactions[-60:, 2].mean()),
                free_fall_acceleration_m_s2=free_fall,
                peak_upward_speed_after_contact_m_s=float(speeds[contact, 2].max()) if contact.any() else None,
                roll_off_time_s=float(t[fell_off][0] + DT) if fell_off.any() else None,
            ))
            records.extend(samples)
            print(name, repeat, tests, flush=True)
    xyz = ("x", "y", "z")
    headers = ["case", "repeat", "step", "step_start_time_s", "broken", "candidate_tension_N",
               "applied_tension_N", "external_downward_load_N"]
    for when in ("before", "after"):
        headers.extend(f"{when}_pos_{axis}_m" for axis in xyz)
        headers.extend(f"{when}_quat_{axis}" for axis in ("w", *xyz))
        headers.extend(f"{when}_vel_{axis}_m_s" for axis in xyz)
        headers.extend(f"{when}_ang_vel_{axis}_rad_s" for axis in xyz)
    headers.extend(f"contact_{axis}_N" for axis in xyz)
    with (output / "samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(records)
    passed = all(all(trial["checks"].values()) for trial in summaries)
    report = {
        "isaac_version": get_version()[0], "isaac_build": get_version()[-1],
        "physics_step_s": DT, "mass_kg": MASS, "radius_m": RADIUS, "weight_N": WEIGHT,
        "threshold_N": THRESHOLD, "rope_rest_length_m": LENGTH, "rope_stiffness_N_m": STIFFNESS,
        "rope_damping_N_s_m": DAMPING, "contact_scope": "support fixtures only",
        "passed": passed, "trials": summaries,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    app = init_simulation_app({"headless": True, "record_video": args.video})
    try:
        passed = run(args.output, args.video)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
