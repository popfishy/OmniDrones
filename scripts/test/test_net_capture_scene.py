"""
Stage 5: Full NetCapture system verification (single or multi-env).

Stage 5a (default): 1 env, no GridCloner issues.
    python scripts/test/test_net_capture_scene.py

Stage 5b: 2 envs, tests GridCloner cloning of cross-hierarchy joints.
    python scripts/test/test_net_capture_scene.py --envs 2

GUI mode (only if local X11 is working):
    python scripts/test/test_net_capture_scene.py --gui
"""

import argparse
import sys
import time
import os

parser = argparse.ArgumentParser()
parser.add_argument("--gui", action="store_true",
                    help="Run with GUI window (requires working X11/GLFW)")
parser.add_argument("--duration", type=float, default=120.0,
                    help="Seconds to keep alive (GUI mode only)")
parser.add_argument("--envs", type=int, default=1,
                    help="Number of environments")
parser.add_argument("--steps", type=int, default=150,
                    help="Number of physics steps")
parser.add_argument("--no-video", action="store_true",
                    help="Skip frame capture and video encoding")
args = parser.parse_args()
# Do not forward this script's CLI flags to Kit/SimulationApp.
sys.argv = [sys.argv[0]]

# Same initialization as train.py
if args.gui:
    import ctypes
    ctypes.CDLL("libX11.so.6").XInitThreads()

from omni_drones import init_simulation_app
from omegaconf import OmegaConf

cfg = OmegaConf.create({
    "headless": not args.gui,
    "record_video": not args.no_video,
    "sim": {"device": "cuda:0"},
})
simulation_app = init_simulation_app(cfg)

import omni.usd
import torch
import numpy as np
from omni_drones.envs.net_capture import NetCapture

# ---- Load task config ----
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
task_cfg = OmegaConf.load(os.path.join(project_root, "cfg/task/NetCapture/NetCapture.yaml"))
base_env = OmegaConf.load(os.path.join(project_root, "cfg/base/env_base.yaml"))
base_sim = OmegaConf.load(os.path.join(project_root, "cfg/base/sim_base.yaml"))
task_cfg = OmegaConf.merge(base_env, base_sim, task_cfg)
task_cfg.env.num_envs = args.envs

cfg = OmegaConf.create({
    "task": task_cfg,
    "sim": task_cfg.sim,
    "env": task_cfg.env,
    "headless": not args.gui,
    "record_video": not args.no_video,
    "viewer": {
        "eye": [8., 0., 6.],
        "lookat": [0., 0., 1.],
        "resolution": [1280, 720],
    },
})

# ---- Create environment ----
print(f"Creating NetCapture scene ({args.envs} env(s))...")
env = NetCapture(cfg, headless=not args.gui)

# ---- Joint integrity check (pre-physics) ----
drone_pos, drone_rot = env.drone.get_world_poses()
rope_pos, rope_rot = env.group.rope_segs_view.get_world_poses()
net_pos, _ = env.group.net_nodes_view.get_world_poses()

drone_n = env.drone.n
rope_links = task_cfg.rope_links
corner_indices = [
    (0, 0),
    (0, task_cfg.net_cols - 1),
    (task_cfg.net_rows - 1, 0),
    (task_cfg.net_rows - 1, task_cfg.net_cols - 1),
]

assert rope_pos.shape[-1] == 3, "get_world_poses() returns positions first"
assert rope_rot.shape[-1] == 4, "get_world_poses() returns orientations second"

rope_path_to_idx = {
    str(path): i for i, path in enumerate(env.group.rope_segs_view.prim_paths)
}
net_path_to_idx = {
    str(path): i for i, path in enumerate(env.group.net_nodes_view.prim_paths)
}


def quat_rotate(q, v):
    """Rotate a vector by a wxyz quaternion."""
    q_xyz = q[1:]
    return v + 2.0 * (
        q[0] * np.cross(q_xyz, v) + np.cross(q_xyz, np.cross(q_xyz, v))
    )


def check_joint_integrity(label, anchor_limit):
    drone_positions, drone_orientations = env.drone.get_world_poses()
    rope_positions, rope_orientations = env.group.rope_segs_view.get_world_poses()
    net_positions, _ = env.group.net_nodes_view.get_world_poses()
    joint_offset = task_cfg.rope_link_length * 3.0 / 8.0
    endpoint_offset = task_cfg.rope_link_length / 4.0 + task_cfg.rope_link_radius
    drone_attachment = np.asarray(task_cfg.drone_attachment_offset, dtype=np.float64)
    endpoint_limit = 0.02
    endpoints_intact = True
    anchors_within_limit = True

    print(f"\n{label} joint integrity:")
    for env_idx in range(args.envs):
        for drone_idx, (row, col) in enumerate(corner_indices):
            prefix = f"/World/envs/env_{env_idx}/Group_0"
            seg_indices = [
                rope_path_to_idx[f"{prefix}/rope_{drone_idx}/seg_{seg_idx}"]
                for seg_idx in range(rope_links)
            ]
            corner_idx = net_path_to_idx[f"{prefix}/net/node_{row}_{col}"]

            seg_pos = rope_positions[seg_indices].cpu().numpy()
            seg_rot = rope_orientations[seg_indices].cpu().numpy()
            drone_p = drone_positions[env_idx, drone_idx, :3].cpu().numpy()
            drone_q = drone_orientations[env_idx, drone_idx].cpu().numpy()
            corner_p = net_positions[corner_idx, :3].cpu().numpy()

            drone_anchor = drone_p + quat_rotate(drone_q, drone_attachment)
            rope_top_anchor = seg_pos[0] + quat_rotate(
                seg_rot[0], np.array([-endpoint_offset, 0.0, 0.0])
            )
            rope_bottom_anchor = seg_pos[-1] + quat_rotate(
                seg_rot[-1], np.array([endpoint_offset, 0.0, 0.0])
            )
            top_error = np.linalg.norm(drone_anchor - rope_top_anchor)
            bottom_error = np.linalg.norm(rope_bottom_anchor - corner_p)
            anchor_errors = []
            for seg_idx in range(1, rope_links):
                anchor_0 = seg_pos[seg_idx - 1] + quat_rotate(
                    seg_rot[seg_idx - 1], np.array([joint_offset, 0.0, 0.0])
                )
                anchor_1 = seg_pos[seg_idx] + quat_rotate(
                    seg_rot[seg_idx], np.array([-joint_offset, 0.0, 0.0])
                )
                anchor_errors.append(np.linalg.norm(anchor_0 - anchor_1))
            max_anchor_error = max(anchor_errors)

            endpoint_pass = top_error < endpoint_limit and bottom_error < endpoint_limit
            anchor_pass = max_anchor_error < anchor_limit
            endpoints_intact &= endpoint_pass
            anchors_within_limit &= anchor_pass
            if not endpoint_pass:
                status = "ENDPOINT FAIL"
            elif not anchor_pass:
                status = "RESIDUAL"
            else:
                status = "PASS"
            print(
                f"  env_{env_idx} rope_{drone_idx}: "
                f"top={top_error:.4f}m, internal_max={max_anchor_error:.4f}m, "
                f"bottom={bottom_error:.4f}m  {status}"
            )
    return endpoints_intact, anchors_within_limit

sys.stdout.flush()
print("\n\n!!!!!!!! DEBUG START !!!!!!!!", flush=True)
try:
    print(f"Rope RigidPrimView: {rope_pos.shape[0]} segments total", flush=True)
    print(f"  rope[0] orientation (wxyz): {tuple(round(v.item(), 3) for v in rope_rot[0])}", flush=True)
except Exception as e:
    print(f"ERROR reading rope_pos: {e}", flush=True)
    import traceback; traceback.print_exc()
for d in range(4):
    idx = rope_path_to_idx[f"/World/envs/env_0/Group_0/rope_{d}/seg_0"]
    print(f"  rope[{idx}] = ({rope_pos[idx,0]:.3f}, {rope_pos[idx,1]:.3f}, {rope_pos[idx,2]:.3f})")
unique = set()
for i in range(rope_pos.shape[0]):
    unique.add((round(rope_pos[i,0].item(), 2), round(rope_pos[i,1].item(), 2), round(rope_pos[i,2].item(), 2)))
print(f"  Unique: {len(unique)}")
unique_sorted = sorted(unique)
sample = unique_sorted[:8]
if len(unique_sorted) > 16:
    sample += [("...", "...", "...")]
    sample += unique_sorted[-8:]
for u in sample:
    print(f"    {u}")
print(f"Drone positions:")
for d in range(drone_n):
    print(f"  drone_{d} = ({drone_pos[0,d,0]:.3f}, {drone_pos[0,d,1]:.3f}, {drone_pos[0,d,2]:.3f})")
print("!!!!!!!! DEBUG END !!!!!!!!\n")
sys.stdout.flush()
initial_endpoints_ok, initial_anchors_ok = check_joint_integrity(
    "Post-reset", anchor_limit=0.05
)

# ---- Run physics + record video ----
total_steps = args.steps
frames = []
capture_video = not args.no_video

print(f"\nRunning {total_steps} physics steps...")
for i in range(total_steps):
    env.sim.step(render=capture_video or args.gui)
    if capture_video:
        frame = env.render(mode="rgb_array")
        frames.append(frame.copy())

    if i % 30 == 0:
        drone_pos, _ = env.drone.get_world_poses()
        d0 = drone_pos[0, 0, :3].cpu().numpy()
        print(f"  step {i:3d}: drone_0=({d0[0]:.2f},{d0[1]:.2f},{d0[2]:.2f})")

# ---- Final joint integrity check ----
post_endpoints_ok, post_anchors_ok = check_joint_integrity(
    "Post-physics (after intentional ground impact)", anchor_limit=0.065
)
all_pass = (
    initial_endpoints_ok
    and initial_anchors_ok
    and post_endpoints_ok
    and post_anchors_ok
)

if all_pass:
    print("\nPASS: all rope endpoints remain attached and D6 residuals are within limits")
elif not (initial_endpoints_ok and post_endpoints_ok):
    print("\nFAIL: at least one drone↔rope or rope↔net endpoint detached")
else:
    print("\nFAIL: rope endpoints are attached, but an internal D6 residual exceeds its limit")

# ---- Save video ----
if capture_video:
    out_dir = os.path.join(os.path.dirname(__file__), "_outputs")
    os.makedirs(out_dir, exist_ok=True)
    suffix = f"_{args.envs}envs"
    out_path = os.path.join(out_dir, f"test_stage5{suffix}.mp4")
    import imageio
    imageio.mimsave(out_path, np.stack(frames), fps=30, codec="libx264")
    print(f"Video saved to: {out_path}")

# ---- Save USD (optional) ----
os.makedirs("outputs", exist_ok=True)
usd_path = f"outputs/test_net_capture_{args.envs}envs.usd"
stage = omni.usd.get_context().get_stage()
stage.Export(usd_path)
print(f"USD saved to: {usd_path}")

if args.gui:
    print(f"\nGUI active — inspect for {args.duration}s (Ctrl-C to exit)")
    try:
        t0 = time.time()
        while time.time() - t0 < args.duration:
            env.sim.step(render=True)
    except KeyboardInterrupt:
        print("\nInterrupted.")

print("Closing...")
env.close()
simulation_app.close()
print("Done.")
if not all_pass:
    raise SystemExit(1)
