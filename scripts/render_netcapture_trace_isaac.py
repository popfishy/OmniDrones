#!/usr/bin/env python3
"""Render a NetCapture trace with Isaac Sim RTX, without running PhysX.

The source poses come from ``eval_netcapture_checkpoint.py``. This process
builds a separate render-only USD stage, references the real Hummingbird asset,
replays the recorded rigid-body transforms, and captures RGB frames through an
Isaac Sim/Replicator camera. No live physics tensor view exists in this process.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from isaacsim import SimulationApp


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
HUMMINGBIRD_USD = (
    PROJECT_ROOT / "omni_drones" / "robots" / "assets" / "usd" / "hummingbird.usd"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a NetCapture .npz trace using Isaac Sim RTX."
    )
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--rt-subframes", type=int, default=2)
    parser.add_argument("--camera-scale", type=float, default=1.75)
    parser.add_argument("--focal-length", type=float, default=35.0)
    parser.add_argument(
        "--drone-usd",
        type=Path,
        default=HUMMINGBIRD_USD,
        help="USD asset referenced for each drone.",
    )
    return parser.parse_args()


def _quat_from_x_axis(direction: np.ndarray) -> np.ndarray:
    """Quaternion wxyz rotating +X onto direction."""
    direction = np.asarray(direction, dtype=np.float64)
    norm = np.linalg.norm(direction)
    if norm < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    target = direction / norm
    source = np.array([1.0, 0.0, 0.0])
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if dot < -0.999999:
        return np.array([0.0, 0.0, 0.0, 1.0])
    cross = np.cross(source, target)
    quat = np.array([1.0 + dot, cross[0], cross[1], cross[2]])
    return quat / np.linalg.norm(quat)


def _as_quatd(Gf, quat_wxyz):
    quat = np.asarray(quat_wxyz, dtype=np.float64)
    return Gf.Quatd(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))


def _safe_rgb(data, width: int, height: int) -> np.ndarray:
    frame = np.asarray(data)
    if frame.size == 0 or frame.ndim != 3:
        raise RuntimeError(f"Isaac RGB annotator returned invalid data shape {frame.shape}.")
    if frame.dtype != np.uint8:
        if np.issubdtype(frame.dtype, np.floating):
            frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
        else:
            frame = frame.astype(np.uint8)
    frame = frame[..., :3]
    if frame.shape[:2] != (height, width):
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(frame)


def main() -> None:
    args = _parse_args()
    trace_path = args.trace.expanduser().resolve()
    if not trace_path.is_file():
        raise FileNotFoundError(trace_path)
    if args.stride < 1:
        raise ValueError("stride must be >= 1")
    drone_usd = args.drone_usd.expanduser().resolve()
    if not drone_usd.is_file():
        raise FileNotFoundError(drone_usd)

    output_path = (
        args.output.expanduser().resolve()
        if args.output is not None
        else trace_path.with_name(trace_path.stem + "_isaac.mp4")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    trace = np.load(trace_path)
    drone_pos = trace["drone_pos"]
    drone_rot = trace["drone_rot"]
    rope_pos = trace["rope_pos"]
    rope_rot = trace["rope_rot"]
    net_pos = trace["net_pos"]
    target_pos = trace["target_pos"]
    dt = float(np.asarray(trace["dt"]).reshape(-1)[0])
    frame_indices = list(range(0, len(drone_pos), args.stride))
    if frame_indices[-1] != len(drone_pos) - 1:
        frame_indices.append(len(drone_pos) - 1)
    fps = args.fps or round(1.0 / (dt * args.stride), 2)

    experience = os.path.join(
        os.environ["EXP_PATH"], "omni.isaac.sim.python.gym.kit"
    )
    simulation_app = SimulationApp(
        {
            "headless": True,
            "width": args.width,
            "height": args.height,
            "anti_aliasing": 1,
        },
        experience=experience,
    )

    try:
        import omni.kit.app

        extension_manager = omni.kit.app.get_app().get_extension_manager()
        extension_manager.set_extension_enabled_immediate(
            "omni.replicator.core", True
        )
        for _ in range(3):
            simulation_app.update()

        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics

        def make_render_only(root_prim) -> tuple[int, int]:
            """Remove physics ownership from a referenced visual asset subtree."""
            usd_api_schemas = (
                UsdPhysics.ArticulationRootAPI,
                UsdPhysics.RigidBodyAPI,
                UsdPhysics.CollisionAPI,
                UsdPhysics.MassAPI,
            )
            physx_api_schemas = tuple(
                schema
                for schema in (
                    getattr(PhysxSchema, "PhysxArticulationAPI", None),
                    getattr(PhysxSchema, "PhysxRigidBodyAPI", None),
                    getattr(PhysxSchema, "PhysxCollisionAPI", None),
                )
                if schema is not None
            )
            removed_apis = 0
            disabled_joints = 0
            for prim in list(Usd.PrimRange(root_prim)):
                if prim.IsA(UsdPhysics.Joint):
                    prim.SetActive(False)
                    disabled_joints += 1
                    continue
                for schema in usd_api_schemas + physx_api_schemas:
                    if prim.HasAPI(schema):
                        prim.RemoveAPI(schema)
                        removed_apis += 1
            return removed_apis, disabled_joints

        print("Isaac RTX: creating render-only USD stage", flush=True)
        rep.settings.set_render_rtx_realtime(antialiasing="FXAA")
        context = omni.usd.get_context()
        context.new_stage()
        simulation_app.update()
        stage = context.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        # Neutral studio-style lighting.
        dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
        dome.CreateIntensityAttr(700.0)
        dome.CreateColorAttr(Gf.Vec3f(0.72, 0.78, 0.9))
        key = UsdLux.DistantLight.Define(stage, "/World/Lights/Key")
        key.CreateIntensityAttr(2500.0)
        key.CreateAngleAttr(2.0)
        key_xform = UsdGeom.Xformable(key)
        key_xform.AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 25.0, -25.0))

        # Ground plane as a thin render-only cube.
        ground = UsdGeom.Cube.Define(stage, "/World/Ground")
        ground.CreateSizeAttr(1.0)
        ground.CreateDisplayColorAttr().Set([Gf.Vec3f(0.18, 0.22, 0.26)])
        ground_xform = UsdGeom.Xformable(ground)
        ground_xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.04))
        ground_xform.AddScaleOp().Set(Gf.Vec3d(16.0, 16.0, 0.08))

        # Target cube.
        target_root = UsdGeom.Xform.Define(stage, "/World/Target")
        target_translate = target_root.AddTranslateOp()
        target = UsdGeom.Cube.Define(stage, "/World/Target/Visual")
        target.CreateSizeAttr(1.0)
        target.CreateDisplayColorAttr().Set([Gf.Vec3f(0.85, 0.08, 0.05)])
        target_xform = UsdGeom.Xformable(target)
        target_xform.AddScaleOp().Set(Gf.Vec3d(0.3, 0.3, 0.3))

        # Real Hummingbird USD references under pose-controlled parent Xforms.
        drone_ops = []
        removed_drone_apis = 0
        disabled_drone_joints = 0
        for drone_idx in range(drone_pos.shape[1]):
            root = UsdGeom.Xform.Define(stage, f"/World/Drones/Drone_{drone_idx}")
            translate = root.AddTranslateOp()
            orient = root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            model = stage.DefinePrim(
                f"/World/Drones/Drone_{drone_idx}/Model", "Xform"
            )
            model.GetReferences().AddReference(str(drone_usd))
            removed_apis, disabled_joints = make_render_only(model)
            removed_drone_apis += removed_apis
            disabled_drone_joints += disabled_joints
            drone_ops.append((translate, orient))
        print(
            "Isaac RTX: converted drone references to render-only assets "
            f"({removed_drone_apis} physics APIs removed, "
            f"{disabled_drone_joints} joints disabled)",
            flush=True,
        )

        # Rope capsules use their recorded rigid-body poses.
        rope_ops = []
        for rope_idx in range(rope_pos.shape[1]):
            rope_row = []
            for seg_idx in range(rope_pos.shape[2]):
                capsule = UsdGeom.Capsule.Define(
                    stage, f"/World/Ropes/Rope_{rope_idx}/Segment_{seg_idx}"
                )
                capsule.CreateAxisAttr(UsdGeom.Tokens.x)
                capsule.CreateHeightAttr(0.05)
                capsule.CreateRadiusAttr(0.02)
                capsule.CreateDisplayColorAttr().Set([Gf.Vec3f(0.32, 0.12, 0.03)])
                xform = UsdGeom.Xformable(capsule)
                translate = xform.AddTranslateOp()
                orient = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
                rope_row.append((translate, orient))
            rope_ops.append(rope_row)

        # Net nodes.
        net_node_ops = []
        for row in range(net_pos.shape[1]):
            node_row = []
            for col in range(net_pos.shape[2]):
                sphere = UsdGeom.Sphere.Define(
                    stage, f"/World/Net/Nodes/Node_{row}_{col}"
                )
                sphere.CreateRadiusAttr(0.027)
                sphere.CreateDisplayColorAttr().Set([Gf.Vec3f(0.08, 0.12, 0.16)])
                node_row.append(UsdGeom.Xformable(sphere).AddTranslateOp())
            net_node_ops.append(node_row)

        # Net edge capsules. Their pose/length is derived from node positions.
        edge_pairs = []
        for row in range(net_pos.shape[1]):
            for col in range(net_pos.shape[2] - 1):
                edge_pairs.append(((row, col), (row, col + 1)))
        for row in range(net_pos.shape[1] - 1):
            for col in range(net_pos.shape[2]):
                edge_pairs.append(((row, col), (row + 1, col)))

        net_edge_ops = []
        for edge_idx, _ in enumerate(edge_pairs):
            capsule = UsdGeom.Capsule.Define(
                stage, f"/World/Net/Edges/Edge_{edge_idx}"
            )
            capsule.CreateAxisAttr(UsdGeom.Tokens.x)
            height_attr = capsule.CreateHeightAttr(0.25)
            capsule.CreateRadiusAttr(0.014)
            capsule.CreateDisplayColorAttr().Set([Gf.Vec3f(0.12, 0.18, 0.22)])
            xform = UsdGeom.Xformable(capsule)
            translate = xform.AddTranslateOp()
            orient = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            net_edge_ops.append((translate, orient, height_attr))

        def set_frame(frame_idx: int) -> None:
            target_translate.Set(Gf.Vec3d(*target_pos[frame_idx].astype(float)))
            for drone_idx, (translate, orient) in enumerate(drone_ops):
                translate.Set(Gf.Vec3d(*drone_pos[frame_idx, drone_idx].astype(float)))
                orient.Set(_as_quatd(Gf, drone_rot[frame_idx, drone_idx]))
            for rope_idx, rope_row in enumerate(rope_ops):
                for seg_idx, (translate, orient) in enumerate(rope_row):
                    translate.Set(
                        Gf.Vec3d(*rope_pos[frame_idx, rope_idx, seg_idx].astype(float))
                    )
                    orient.Set(_as_quatd(Gf, rope_rot[frame_idx, rope_idx, seg_idx]))
            for row, node_row in enumerate(net_node_ops):
                for col, translate in enumerate(node_row):
                    translate.Set(Gf.Vec3d(*net_pos[frame_idx, row, col].astype(float)))
            for edge_idx, ((r0, c0), (r1, c1)) in enumerate(edge_pairs):
                p0 = net_pos[frame_idx, r0, c0]
                p1 = net_pos[frame_idx, r1, c1]
                delta = p1 - p0
                midpoint = (p0 + p1) / 2.0
                translate, orient, height_attr = net_edge_ops[edge_idx]
                translate.Set(Gf.Vec3d(*midpoint.astype(float)))
                orient.Set(_as_quatd(Gf, _quat_from_x_axis(delta)))
                height_attr.Set(float(max(np.linalg.norm(delta) - 0.028, 0.005)))

        # Fixed camera framing over the entire recorded trajectory.
        all_points = np.concatenate(
            [
                drone_pos.reshape(-1, 3),
                rope_pos.reshape(-1, 3),
                net_pos.reshape(-1, 3),
                target_pos.reshape(-1, 3),
            ],
            axis=0,
        )
        finite = all_points[np.isfinite(all_points).all(axis=-1)]
        lower, upper = finite.min(axis=0), finite.max(axis=0)
        center = (lower + upper) / 2.0
        extent = max(float((upper - lower).max()), 2.5)
        eye = center + extent * args.camera_scale * np.array([1.15, -1.35, 0.8])

        camera = rep.create.camera(
            position=tuple(eye.tolist()),
            look_at=tuple(center.tolist()),
            focal_length=args.focal_length,
        )
        render_product = rep.create.render_product(
            camera, (args.width, args.height)
        )
        rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb.attach([render_product])

        print("Isaac RTX: warming up camera", flush=True)
        set_frame(frame_indices[0])
        for _ in range(6):
            rep.orchestrator.step(
                rt_subframes=max(1, args.rt_subframes), pause_timeline=True
            )

        writer = imageio.get_writer(
            str(output_path),
            fps=fps,
            codec="libx264",
            quality=8,
            macro_block_size=16,
            ffmpeg_log_level="error",
        )
        try:
            for output_idx, frame_idx in enumerate(frame_indices):
                set_frame(frame_idx)
                rep.orchestrator.step(
                    rt_subframes=max(1, args.rt_subframes), pause_timeline=True
                )
                frame = _safe_rgb(rgb.get_data(), args.width, args.height)
                net_center = net_pos[frame_idx].reshape(-1, 3).mean(axis=0)
                distance = np.linalg.norm(net_center - target_pos[frame_idx])
                caption = (
                    f"step {frame_idx:04d}  t={frame_idx * dt:5.2f}s  "
                    f"net-target={distance:5.3f}m"
                )
                caption_pos = (24, args.height - 28)
                cv2.putText(
                    frame,
                    caption,
                    caption_pos,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (20, 20, 20),
                    5,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    caption,
                    caption_pos,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (245, 245, 245),
                    2,
                    cv2.LINE_AA,
                )
                writer.append_data(frame)
                if output_idx % 25 == 0 or output_idx == len(frame_indices) - 1:
                    print(
                        f"Isaac RTX rendering frame "
                        f"{output_idx + 1}/{len(frame_indices)}"
                    )
        finally:
            writer.close()
            rgb.detach()

        print(f"Isaac Sim RTX video saved to: {output_path}")
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
