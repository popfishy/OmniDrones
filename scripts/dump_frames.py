"""Save first 30 frames as individual images with drone z-coordinates."""
import ctypes
ctypes.CDLL("libX11.so.6").XInitThreads()

import os, sys, numpy as np, torch

from omni_drones import init_simulation_app
from omegaconf import OmegaConf

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
task_cfg = OmegaConf.load(os.path.join(project_root, "cfg/task/NetCapture/NetCapture.yaml"))
base_env = OmegaConf.load(os.path.join(project_root, "cfg/base/env_base.yaml"))
base_sim = OmegaConf.load(os.path.join(project_root, "cfg/base/sim_base.yaml"))
task_cfg = OmegaConf.merge(base_env, base_sim, task_cfg)
task_cfg.env.num_envs = 1

cfg = OmegaConf.create({
    "headless": True, "sim": task_cfg.sim, "env": task_cfg.env, "task": task_cfg,
    "viewer": {"eye": [8., 0., 6.], "lookat": [0., 0., 1.], "resolution": [1280, 720]},
})
init_simulation_app(cfg)

from omni_drones.envs.net_capture import NetCapture
env = NetCapture(cfg, headless=True)

out_dir = os.path.join(project_root, "scripts", "_outputs", "frame_by_frame")
os.makedirs(out_dir, exist_ok=True)

from PIL import Image
frames_saved = 0
max_frames = 30

# Step without RL — just physics + gravity
for i in range(max_frames):
    env.sim.step(render=True)
    frame = env.render(mode="rgb_array")
    img = Image.fromarray(frame)
    img.save(os.path.join(out_dir, f"frame_{i:04d}.png"))
    frames_saved += 1
    # Check positions each frame
    drone_pos, _ = env.drone.get_world_poses()
    _, rope_pos = env.group.rope_segs_view.get_world_poses()
    print(f"Frame {i:04d}: drone_0=({drone_pos[0,0,0]:.2f},{drone_pos[0,0,1]:.2f},{drone_pos[0,0,2]:.2f})  "
          f"rope_0=({rope_pos[0,0]:.2f},{rope_pos[0,1]:.2f},{rope_pos[0,2]:.2f})")

print(f"\nSaved {frames_saved} frames to {out_dir}")
env.close()
