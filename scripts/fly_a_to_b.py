"""
从 A 点飞行到 B 点的演示脚本 —— Headless + 视频录制版

用法:
    python scripts/fly_a_to_b.py
    （在代码中直接改 START_POS / RANDOM_START）
"""

import os
import torch
import hydra
from omegaconf import OmegaConf

from omni_drones import init_simulation_app


@hydra.main(version_base=None, config_path="../cfg", config_name="train")
def main(cfg):
    OmegaConf.set_struct(cfg, False)

    cfg.headless = True
    cfg.task.drone_model.name = "DifferentialUAV"
    # cfg.task.drone_model.name = "Hummingbird"
    cfg.task.drone_model.controller = "LeePositionController"
    cfg.env.num_envs = 1

    # ---- Param ----
    RANDOM_START = False
    # START_POS = (3, 3, 0.5)
    START_POS = (0, 0, 3)
    TARGET_POS = (1.0, 0.0, 2.0)
    TARGET_YAW = 0      # rad, 0=朝+X, 1.57=朝+Y
    # ----------------

    init_simulation_app(cfg)

    from omni_drones.envs.single.hover import Hover
    env = Hover(cfg, headless=cfg.headless)

    env.enable_render(True)
    env.controller = env.controller.to(env.device)

    target_pos = torch.tensor([TARGET_POS], device=env.device)
    target_yaw = torch.tensor([TARGET_YAW], device=env.device)

    env.reset()

    env_ids = torch.tensor([0], device=env.device)
    if not RANDOM_START:
        start_pos = torch.tensor([START_POS], device=env.device)
        start_rot = torch.tensor([[1., 0., 0., 0.]], device=env.device)
        env.drone.set_world_poses(
            start_pos + env.envs_positions[env_ids].unsqueeze(1),
            start_rot, env_ids,
        )
        env.drone.set_velocities(torch.zeros(1, 1, 6, device=env.device), env_ids)

    init_pos = env.drone.get_state()[0, 0, :3].tolist()
    fps = 1.0 / (cfg.sim.dt * cfg.sim.substeps)
    total_steps = 500

    def _get_yaw(rot_quat):
        """从四元数提取 yaw (绕Z轴旋转角)"""
        w, x, y, z = rot_quat
        R00 = 1 - 2*y*y - 2*z*z
        R10 = 2*x*y + 2*w*z
        return torch.atan2(R10, R00).item()

    init_rot = env.drone.get_state()[0, 0, 3:7].tolist()
    init_yaw = _get_yaw(torch.tensor(init_rot))

    print("-" * 50)
    print(f"起始: {[f'{v:.2f}' for v in init_pos]}  yaw={init_yaw*57.3:.1f}°")
    print(f"目标: {target_pos.tolist()}  yaw={TARGET_YAW*57.3:.1f}°")
    print(f"录制帧率: {fps:.1f} fps")
    print("-" * 50)

    frames = []
    for i in range(total_steps + 1):
        state = env.drone.get_state()[0, 0]
        root_state = state[..., :13]
        rotor_cmds = env.controller.compute(
            root_state.unsqueeze(0),
            target_pos=target_pos,
            target_yaw=target_yaw.unsqueeze(0),
        )
        env.drone.apply_action(rotor_cmds)
        env.sim.step(render=True)
        frame = env.render(mode="rgb_array")
        frames.append(frame)

        if i % 50 == 0:
            pos = env.drone.get_state()[0, 0, :3]
            rot = env.drone.get_state()[0, 0, 3:7]
            yaw = _get_yaw(rot)
            x, y, z = pos.tolist()
            dist = torch.norm(pos - target_pos).item()
            print(f"步 [{i:4d}/{total_steps}] | 坐标: X={x:>6.2f}, Y={y:>6.2f}, Z={z:>5.2f}  yaw={yaw*57.3:>6.1f}° | 距目标: {dist:.2f}m")

    print("-" * 50)
    print("飞行任务结束！正在保存视频...")

    output_dir = "results_video"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "fly_a_to_b.mp4")

    import imageio
    import numpy as np

    frames_array = np.stack(frames)
    imageio.mimsave(output_path, frames_array, fps=fps, codec="libx264")
    print(f"视频已保存至: {os.path.abspath(output_path)}")
    print(f"共 {len(frames)} 帧, {fps:.1f} fps")

    env.close()


if __name__ == "__main__":
    main()
