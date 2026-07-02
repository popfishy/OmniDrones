"""
Stage 5: Full NetCapture system verification (single or multi-env).

Stage 5a (default): 1 env, no GridCloner issues.
    python scripts/test_net_capture_scene.py

Stage 5b: 2 envs, tests GridCloner cloning of cross-hierarchy joints.
    python scripts/test_net_capture_scene.py --envs 2

GUI mode (only if local X11 is working):
    python scripts/test_net_capture_scene.py --gui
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
args = parser.parse_args()

# Same initialization as train.py
import ctypes
ctypes.CDLL("libX11.so.6").XInitThreads()

from omni_drones import init_simulation_app
from omegaconf import OmegaConf

cfg = OmegaConf.create({
    "headless": not args.gui,
    "sim": {"device": "cuda:0"},
})
init_simulation_app(cfg)

import omni.usd
import torch
import numpy as np
from omni_drones.envs.net_capture import NetCapture

# ---- Load task config ----
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
    "viewer": {
        "eye": [8., 0., 6.],
        "lookat": [0., 0., 1.],
        "resolution": [1280, 720],
    },
})

# ---- Create environment ----
print(f"Creating NetCapture scene ({args.envs} env(s))...")
env = NetCapture(cfg, headless=not args.gui)

print("A1", flush=True)
# ---- Joint integrity check (pre-physics) ----
drone_pos = env.drone.get_world_poses()[0]
print("A2", flush=True)
_, rope_pos = env.group.rope_segs_view.get_world_poses()
_, net_pos = env.group.net_nodes_view.get_world_poses()

drone_n = env.drone.n
rope_per_env = rope_pos.shape[0] // args.envs
net_per_env = net_pos.shape[0] // args.envs

sys.stdout.flush()
print("\n\n!!!!!!!! DEBUG START !!!!!!!!", flush=True)
try:
    print(f"Rope RigidPrimView: {rope_pos.shape[0]} segments total", flush=True)
except Exception as e:
    print(f"ERROR reading rope_pos: {e}", flush=True)
    import traceback; traceback.print_exc()
for d in range(4):
    idx = d * (rope_pos.shape[0] // 4)
    print(f"  rope[{idx}] = ({rope_pos[idx,0]:.3f}, {rope_pos[idx,1]:.3f}, {rope_pos[idx,2]:.3f})")
unique = set()
for i in range(rope_pos.shape[0]):
    unique.add((round(rope_pos[i,0].item(), 2), round(rope_pos[i,1].item(), 2), round(rope_pos[i,2].item(), 2)))
print(f"  Unique: {len(unique)}")
for u in sorted(unique): print(f"    {u}")
print(f"Drone positions:")
for d in range(drone_n):
    print(f"  drone_{d} = ({drone_pos[0,d,0]:.3f}, {drone_pos[0,d,1]:.3f}, {drone_pos[0,d,2]:.3f})")
print("!!!!!!!! DEBUG END !!!!!!!!\n")
sys.stdout.flush()
for d in range(drone_n):
    seg0_idx = d * rope_per_env // drone_n
    d_pos = drone_pos[0, d, :3].cpu().numpy()
    s0_pos = rope_pos[seg0_idx, :3].cpu().numpy()
    print(f"  drone_{d}↔rope[{seg0_idx}]: {np.linalg.norm(d_pos - s0_pos):.3f}m  "
          f"drone=({d_pos[0]:.2f},{d_pos[1]:.2f},{d_pos[2]:.2f})  "
          f"rope=({s0_pos[0]:.2f},{s0_pos[1]:.2f},{s0_pos[2]:.2f})")

# ---- Run physics + record video ----
total_steps = 150
frames = []

print(f"\nRunning {total_steps} physics steps...")
for i in range(total_steps):
    env.sim.step(render=True)
    frame = env.render(mode="rgb_array")
    frames.append(frame.copy())

    if i % 30 == 0:
        drone_pos, _ = env.drone.get_world_poses()
        d0 = drone_pos[0, 0, :3].cpu().numpy()
        print(f"  step {i:3d}: drone_0=({d0[0]:.2f},{d0[1]:.2f},{d0[2]:.2f})")

# ---- Final joint integrity check ----
drone_pos, _ = env.drone.get_world_poses()
_, rope_pos = env.group.rope_segs_view.get_world_poses()
_, net_pos = env.group.net_nodes_view.get_world_poses()

print("\nPost-physics joint anchor distances (env_0):")
drone_pos_final, _ = env.drone.get_world_poses()
_, rope_pos_final = env.group.rope_segs_view.get_world_poses()
all_pass = True
for d in range(drone_n):
    seg0_idx = d * rope_per_env // drone_n
    d_pos = drone_pos_final[0, d, :3].cpu().numpy()
    s0_pos = rope_pos_final[seg0_idx, :3].cpu().numpy()
    d2s0 = np.linalg.norm(d_pos - s0_pos)
    print(f"  drone_{d}↔rope[{seg0_idx}]: {d2s0:.3f}m  {'PASS' if d2s0 < 0.5 else 'FAIL'}")
    if d2s0 > 0.5:
        all_pass = False
        print(f"    drone=({d_pos[0]:.2f},{d_pos[1]:.2f},{d_pos[2]:.2f})  "
              f"rope=({s0_pos[0]:.2f},{s0_pos[1]:.2f},{s0_pos[2]:.2f})")

# If multi-env, check env_1 too
if args.envs > 1:
    print(f"\nPost-physics joint anchor distances (env_1):")
    for d in range(drone_n):
        seg0_idx = rope_per_env + d * rope_per_env // drone_n
        d_pos = drone_pos_final[1, d, :3].cpu().numpy()
        s0_pos = rope_pos_final[seg0_idx, :3].cpu().numpy()
        d2s0 = np.linalg.norm(d_pos - s0_pos)
        print(f"  drone_{d}↔seg_0: {d2s0:.3f}m  {'PASS' if d2s0 < 0.5 else 'FAIL'}")
        if d2s0 > 0.5:
            all_pass = False

print(f"\n{'PASS' if all_pass else 'FAIL'}: "
      f"{'All drone↔rope connections intact' if all_pass else 'Connection(s) broken!'}")

# ---- Save video ----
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
print("Done.")
