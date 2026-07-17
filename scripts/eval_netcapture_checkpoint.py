#!/usr/bin/env python3
"""Evaluate a NetCapture checkpoint and generate a diagnostic MP4.

Isaac Sim runs headlessly with rendering disabled. The script records the real
Direct-GPU PhysX poses into an ``.npz`` trace, closes Isaac Sim, and then starts
the pure-matplotlib renderer in ``render_netcapture_trace.py``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torchrl.envs.transforms import Compose, InitTracker, TransformedEnv
from torchrl.envs.utils import ExplorationType, set_exploration_type

from omni_drones import init_simulation_app
from omni_drones.learning import ALGOS
from omni_drones.utils.torchrl.transforms import (
    FromDiscreteAction,
    FromMultiDiscreteAction,
    ravel_composite,
)


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


def _parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Load a NetCapture checkpoint, run one deterministic headless "
            "episode, and generate an offline diagnostic video."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "netcapture_eval",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Maximum evaluation steps; -1 uses the task episode length.",
    )
    parser.add_argument(
        "--video-stride",
        type=int,
        default=2,
        help="Render every Nth recorded physics frame.",
    )
    parser.add_argument("--video-fps", type=float, default=None)
    parser.add_argument(
        "--trace-only",
        action="store_true",
        help="Only save the physics trace and metrics; do not create MP4.",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Output file prefix (default: checkpoint stem plus seed).",
    )
    parser.add_argument(
        "hydra_overrides",
        nargs="*",
        help="Optional Hydra overrides, for example task.action_scale=0.8.",
    )
    args = parser.parse_args()
    return args, args.hydra_overrides


def _compose_config(overrides: Iterable[str]):
    default_overrides = [
        "task=NetCapture/NetCapture",
        "algo=mappo",
        "headless=true",
        "record_video=false",
        "wandb.mode=disabled",
    ]
    # Compose from the repository-wide config root. Using scripts/train.yaml
    # here would make its relative Hydra search path depend on the caller's cwd.
    with initialize_config_dir(
        version_base=None, config_dir=str(PROJECT_ROOT / "cfg")
    ):
        cfg = compose(config_name="train", overrides=default_overrides + list(overrides))
    try:
        OmegaConf.register_new_resolver("eval", eval)
    except ValueError:
        pass
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)

    # This evaluation path must never initialize the viewport/Replicator stack.
    cfg.headless = True
    cfg.record_video = False
    cfg.wandb.mode = "disabled"
    cfg.env.num_envs = 1
    cfg.task.env.num_envs = 1
    if cfg.task.name != "NetCapture":
        raise ValueError(f"Expected NetCapture task, got {cfg.task.name!r}.")
    return cfg


def _make_env_and_policy(cfg, base_env):
    transforms = [InitTracker()]
    if cfg.task.get("ravel_obs", False):
        transforms.append(
            ravel_composite(base_env.observation_spec, ("agents", "observation"))
        )
    if cfg.task.get("ravel_obs_central", False):
        transforms.append(
            ravel_composite(
                base_env.observation_spec, ("agents", "observation_central")
            )
        )

    action_transform = cfg.task.get("action_transform", None)
    if action_transform is not None:
        if action_transform.startswith("multidiscrete"):
            transforms.append(
                FromMultiDiscreteAction(int(action_transform.split(":")[1]))
            )
        elif action_transform.startswith("discrete"):
            transforms.append(FromDiscreteAction(int(action_transform.split(":")[1])))
        else:
            raise NotImplementedError(f"Unknown action transform: {action_transform}")

    env = TransformedEnv(base_env, Compose(*transforms)).eval()
    policy_cls = ALGOS[cfg.algo.name.lower()]
    policy = policy_cls(
        cfg.algo,
        env.observation_spec,
        env.action_spec,
        env.reward_spec,
        device=base_env.device,
    )
    return env, policy


def _index_table(paths, pattern: str, shape: tuple[int, ...]) -> torch.Tensor:
    table = np.full(shape, -1, dtype=np.int64)
    regex = re.compile(pattern)
    for flat_idx, path in enumerate(paths):
        match = regex.search(str(path))
        if match is None:
            continue
        index = tuple(int(group) for group in match.groups())
        table[index] = flat_idx
    if (table < 0).any():
        missing = np.argwhere(table < 0).tolist()
        raise RuntimeError(f"Could not map physics prim paths; missing indices: {missing}")
    return torch.as_tensor(table, dtype=torch.long)


class NetCaptureTraceRecorder:
    def __init__(self, base_env):
        self.base_env = base_env
        self.device = base_env.device
        self.env_offset = base_env.envs_positions[0].detach().cpu().numpy()

        self.net_indices = _index_table(
            base_env.group.net_nodes_view.prim_paths,
            r"/net/node_(\d+)_(\d+)$",
            (base_env.net_rows, base_env.net_cols),
        ).to(self.device)
        self.rope_indices = _index_table(
            base_env.group.rope_segs_view.prim_paths,
            r"/rope_(\d+)/seg_(\d+)$",
            (base_env.drone.n, base_env.cfg.task.rope_links),
        ).to(self.device)

        self.drone_pos = []
        self.drone_rot = []
        self.rope_pos = []
        self.rope_rot = []
        self.net_pos = []
        self.net_rot = []
        self.target_pos = []

    @staticmethod
    def _numpy(tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().cpu().numpy().copy()

    @torch.no_grad()
    def capture(self, *_args):
        drone_pos, drone_rot = self.base_env.drone.get_world_poses(clone=True)
        drone_pos = drone_pos.reshape(self.base_env.num_envs, self.base_env.drone.n, 3)[0]
        drone_rot = drone_rot.reshape(self.base_env.num_envs, self.base_env.drone.n, 4)[0]

        rope_pos, rope_rot = self.base_env.group.rope_segs_view.get_world_poses(
            clone=True
        )
        rope_pos = rope_pos.reshape(-1, 3)[self.rope_indices]
        rope_rot = rope_rot.reshape(-1, 4)[self.rope_indices]

        net_pos, net_rot = self.base_env.group.net_nodes_view.get_world_poses(clone=True)
        net_pos = net_pos.reshape(-1, 3)[self.net_indices]
        net_rot = net_rot.reshape(-1, 4)[self.net_indices]

        target_pos, _ = self.base_env.target.get_world_poses()
        target_pos = target_pos.reshape(-1, 3)[0]

        offset = torch.as_tensor(self.env_offset, device=self.device)
        self.drone_pos.append(self._numpy(drone_pos - offset))
        self.drone_rot.append(self._numpy(drone_rot))
        self.rope_pos.append(self._numpy(rope_pos - offset))
        self.rope_rot.append(self._numpy(rope_rot))
        self.net_pos.append(self._numpy(net_pos - offset))
        self.net_rot.append(self._numpy(net_rot))
        self.target_pos.append(self._numpy(target_pos - offset))

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "drone_pos": np.stack(self.drone_pos),
            "drone_rot": np.stack(self.drone_rot),
            "rope_pos": np.stack(self.rope_pos),
            "rope_rot": np.stack(self.rope_rot),
            "net_pos": np.stack(self.net_pos),
            "net_rot": np.stack(self.net_rot),
            "target_pos": np.stack(self.target_pos),
        }


def _trajectory_metrics(arrays, cfg, total_reward: float, terminated: bool):
    drone_pos = arrays["drone_pos"]
    drone_rot = arrays["drone_rot"]
    rope_pos = arrays["rope_pos"]
    rope_rot = arrays["rope_rot"]
    net_pos = arrays["net_pos"]
    target_pos = arrays["target_pos"]

    net_center = net_pos.reshape(len(net_pos), -1, 3).mean(axis=1)
    target_dist = np.linalg.norm(net_center - target_pos, axis=-1)
    drone_displacement = np.linalg.norm(drone_pos - drone_pos[0:1], axis=-1)
    net_displacement = np.linalg.norm(net_center - net_center[0], axis=-1)

    corners = np.stack(
        [
            net_pos[:, 0, 0],
            net_pos[:, 0, -1],
            net_pos[:, -1, 0],
            net_pos[:, -1, -1],
        ],
        axis=1,
    )
    def quat_rotate(q, v):
        """Rotate vectors by wxyz quaternions, broadcasting leading axes."""
        q_xyz = q[..., 1:]
        return v + 2.0 * (
            q[..., :1] * np.cross(q_xyz, v) + np.cross(q_xyz, np.cross(q_xyz, v))
        )

    endpoint_offset = (
        float(cfg.task.rope_link_length) / 4.0
        + float(cfg.task.get("rope_link_radius", 0.02))
    )
    drone_attachment = np.asarray(
        cfg.task.get("drone_attachment_offset", [0.0, 0.0, -0.06]),
        dtype=drone_pos.dtype,
    )
    drone_anchors = drone_pos + quat_rotate(drone_rot, drone_attachment)
    rope_top_anchors = rope_pos[:, :, 0] + quat_rotate(
        rope_rot[:, :, 0],
        np.asarray([-endpoint_offset, 0.0, 0.0], dtype=rope_pos.dtype),
    )
    rope_bottom_anchors = rope_pos[:, :, -1] + quat_rotate(
        rope_rot[:, :, -1],
        np.asarray([endpoint_offset, 0.0, 0.0], dtype=rope_pos.dtype),
    )
    rope_top_error = np.linalg.norm(rope_top_anchors - drone_anchors, axis=-1)
    rope_bottom_error = np.linalg.norm(rope_bottom_anchors - corners, axis=-1)
    joint_offset = float(cfg.task.rope_link_length) * 3.0 / 8.0
    internal_anchor_0 = rope_pos[:, :, :-1] + quat_rotate(
        rope_rot[:, :, :-1],
        np.asarray([joint_offset, 0.0, 0.0], dtype=rope_pos.dtype),
    )
    internal_anchor_1 = rope_pos[:, :, 1:] + quat_rotate(
        rope_rot[:, :, 1:],
        np.asarray([-joint_offset, 0.0, 0.0], dtype=rope_pos.dtype),
    )
    rope_internal_anchor_error = np.linalg.norm(
        internal_anchor_0 - internal_anchor_1, axis=-1
    )

    max_drone_motion = float(drone_displacement.max())
    max_net_motion = float(net_displacement.max())
    max_endpoint_error = float(
        max(rope_top_error.max(), rope_bottom_error.max())
    )
    return {
        "physics_steps": int(len(net_pos) - 1),
        "duration_seconds": float((len(net_pos) - 1) * cfg.sim.dt),
        "total_mean_agent_reward": float(total_reward),
        "terminated": bool(terminated),
        "initial_target_distance_m": float(target_dist[0]),
        "final_target_distance_m": float(target_dist[-1]),
        "minimum_target_distance_m": float(target_dist.min()),
        "maximum_net_displacement_m": max_net_motion,
        "maximum_drone_displacement_m": max_drone_motion,
        "maximum_rope_top_error_m": float(rope_top_error.max()),
        "maximum_rope_bottom_error_m": float(rope_bottom_error.max()),
        "maximum_rope_internal_anchor_error_m": float(
            rope_internal_anchor_error.max()
        ),
        "scene_motion_detected": bool(max(max_drone_motion, max_net_motion) > 0.01),
        "rope_endpoints_within_5cm": bool(max_endpoint_error < 0.05),
        "rope_internal_anchors_within_5cm": bool(
            rope_internal_anchor_error.max() < 0.05
        ),
    }


def _run_evaluation(args, cfg) -> tuple[Path, Path, Path]:
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    simulation_app = init_simulation_app(cfg)
    trace_path = metadata_path = video_path = None
    try:
        from omni_drones.envs.isaac_env import IsaacEnv

        env_class = IsaacEnv.REGISTRY[cfg.task.name]
        base_env = env_class(cfg, headless=True)
        base_env.enable_render(False)
        base_env.eval()
        env, policy = _make_env_and_policy(cfg, base_env)
        env.set_seed(args.seed)

        state_dict = torch.load(checkpoint, map_location=base_env.device)
        policy.load_state_dict(state_dict)
        if hasattr(policy, "actor"):
            policy.actor.eval()
        if hasattr(policy, "critic"):
            policy.critic.eval()
        print(f"Loaded checkpoint: {checkpoint}")

        recorder = NetCaptureTraceRecorder(base_env)
        initial_td = env.reset()
        recorder.capture()
        max_steps = (
            base_env.max_episode_length if args.max_steps < 1 else args.max_steps
        )

        with torch.no_grad(), set_exploration_type(ExplorationType.MODE):
            trajectory = env.rollout(
                max_steps=max_steps,
                policy=policy,
                callback=recorder.capture,
                auto_reset=False,
                tensordict=initial_td,
                break_when_any_done=True,
                return_contiguous=True,
            )
        recorder.capture()  # rollout callbacks omit the terminal/last frame

        arrays = recorder.arrays()
        reward = trajectory.get(("next", "agents", "reward"))
        total_reward = reward.mean(dim=-2).sum().item()
        terminated = bool(
            trajectory.get(("next", "terminated"))[..., -1, :].any().item()
        )
        metrics = _trajectory_metrics(arrays, cfg, total_reward, terminated)

        name = args.name or f"{checkpoint.stem}_seed{args.seed}"
        trace_path = output_dir / f"{name}.npz"
        metadata_path = output_dir / f"{name}.json"
        video_path = output_dir / f"{name}.mp4"
        np.savez_compressed(
            trace_path,
            **arrays,
            dt=np.asarray([cfg.sim.dt], dtype=np.float32),
        )
        metadata = {
            "checkpoint": str(checkpoint),
            "trace": str(trace_path),
            "video": None if args.trace_only else str(video_path),
            "seed": args.seed,
            "task": cfg.task.name,
            "algorithm": cfg.algo.name,
            "metrics": metrics,
        }
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        print(f"Trace saved to: {trace_path}")
        print(f"Metrics saved to: {metadata_path}")

        # SimulationApp.close() terminates the Kit process before Python can
        # reliably execute more statements. Run the CPU-only renderer in a
        # child process while the completed PhysX scene is idle, then close Kit.
        if not args.trace_only:
            command = [
                sys.executable,
                str(SCRIPT_DIR / "render_netcapture_trace.py"),
                str(trace_path),
                "--output",
                str(video_path),
                "--stride",
                str(args.video_stride),
            ]
            if args.video_fps is not None:
                command.extend(["--fps", str(args.video_fps)])
            subprocess.run(command, check=True, cwd=PROJECT_ROOT)
            print(f"Video saved to: {video_path}")
    finally:
        simulation_app.close()
    return trace_path, metadata_path, video_path


def main() -> None:
    args, hydra_overrides = _parse_args()
    cfg = _compose_config(hydra_overrides)
    print(OmegaConf.to_yaml(cfg))
    trace_path, metadata_path, video_path = _run_evaluation(args, cfg)
    print(f"Completed trace: {trace_path}")
    print(f"Completed metrics: {metadata_path}")
    if not args.trace_only:
        print(f"Completed video: {video_path}")


if __name__ == "__main__":
    main()
