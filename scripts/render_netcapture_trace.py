#!/usr/bin/env python3
"""Render a NetCapture pose trace without starting Isaac Sim.

The input ``.npz`` file is produced by ``eval_netcapture_checkpoint.py``.
Only recorded PhysX poses are visualized, so this renderer never touches the
live Direct-GPU physics scene.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np


# Keep matplotlib's cache in a writable location on headless machines.
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "omnidrones-matplotlib")
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio


DRONE_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render an exported NetCapture physics trace to MP4."
    )
    parser.add_argument("trace", type=Path, help="Path to a NetCapture .npz trace.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output MP4 path (default: next to trace).",
    )
    parser.add_argument(
        "--stride", type=int, default=2, help="Render every Nth physics frame."
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Video FPS (default: derived from physics dt and stride).",
    )
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--elev", type=float, default=25.0)
    parser.add_argument("--azim", type=float, default=-60.0)
    return parser.parse_args()


def _quat_to_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert normalized wxyz quaternions to 3x3 rotation matrices."""
    quat = np.asarray(quat_wxyz, dtype=np.float64)
    quat = quat / np.clip(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-12, None)
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    ).reshape(quat.shape[:-1] + (3, 3))


def _equal_bounds(points: np.ndarray, minimum_span: float = 2.0):
    finite = points[np.isfinite(points).all(axis=-1)]
    if finite.size == 0:
        return (-1, 1), (-1, 1), (0, 2)
    lower = finite.min(axis=0)
    upper = finite.max(axis=0)
    center = (lower + upper) / 2
    span = max(float((upper - lower).max()), minimum_span) * 1.15
    half = span / 2
    return tuple((center[i] - half, center[i] + half) for i in range(3))


def render_trace(
    trace_path: Path,
    output_path: Path | None = None,
    *,
    stride: int = 2,
    fps: float | None = None,
    width: int = 960,
    height: int = 720,
    elev: float = 25.0,
    azim: float = -60.0,
) -> Path:
    trace_path = trace_path.expanduser().resolve()
    if not trace_path.is_file():
        raise FileNotFoundError(trace_path)
    if stride < 1:
        raise ValueError("stride must be >= 1")

    data = np.load(trace_path)
    drone_pos = data["drone_pos"]
    drone_rot = data["drone_rot"]
    rope_pos = data["rope_pos"]
    net_pos = data["net_pos"]
    target_pos = data["target_pos"]
    dt = float(np.asarray(data["dt"]).reshape(-1)[0])

    if output_path is None:
        output_path = trace_path.with_suffix(".mp4")
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frame_indices = list(range(0, len(drone_pos), stride))
    if frame_indices[-1] != len(drone_pos) - 1:
        frame_indices.append(len(drone_pos) - 1)
    if fps is None:
        fps = max(1.0, round(1.0 / (dt * stride), 2))

    all_points = np.concatenate(
        [
            drone_pos.reshape(-1, 3),
            rope_pos.reshape(-1, 3),
            net_pos.reshape(-1, 3),
            target_pos.reshape(-1, 3),
        ],
        axis=0,
    )
    xlim, ylim, zlim = _equal_bounds(all_points)

    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")

    writer = imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=16,
        ffmpeg_log_level="error",
    )
    try:
        for frame_no, t_idx in enumerate(frame_indices):
            ax.cla()
            drones = drone_pos[t_idx]
            rotations = _quat_to_matrix(drone_rot[t_idx])
            ropes = rope_pos[t_idx]
            net = net_pos[t_idx]
            target = target_pos[t_idx]

            # Net rows and columns.
            for row in net:
                ax.plot(row[:, 0], row[:, 1], row[:, 2], color="#404040", linewidth=1.5)
            for col in np.swapaxes(net, 0, 1):
                ax.plot(col[:, 0], col[:, 1], col[:, 2], color="#404040", linewidth=1.5)
            ax.scatter(
                net[..., 0], net[..., 1], net[..., 2],
                s=10, c="#606060", depthshade=False,
            )

            # Rope polylines and drone body axes.
            for drone_idx, (drone, rotation, rope) in enumerate(
                zip(drones, rotations, ropes)
            ):
                color = DRONE_COLORS[drone_idx % len(DRONE_COLORS)]
                ax.plot(
                    rope[:, 0], rope[:, 1], rope[:, 2],
                    color=color, linewidth=2.0,
                )
                arm_length = 0.18
                body_x = rotation[:, 0] * arm_length
                body_y = rotation[:, 1] * arm_length
                for axis in (body_x, body_y):
                    segment = np.stack((drone - axis, drone + axis))
                    ax.plot(
                        segment[:, 0], segment[:, 1], segment[:, 2],
                        color=color, linewidth=4.0,
                    )
                ax.scatter(*drone, s=45, c=color, depthshade=False)
                ax.text(*drone, f" D{drone_idx}", color=color, fontsize=9)

            ax.scatter(
                *target,
                marker="*",
                s=180,
                c="#d62728",
                edgecolors="black",
                linewidths=0.5,
                depthshade=False,
                label="target",
            )

            net_center = net.reshape(-1, 3).mean(axis=0)
            target_dist = float(np.linalg.norm(net_center - target))
            ax.scatter(
                *net_center,
                marker="o",
                s=60,
                facecolors="none",
                edgecolors="#17becf",
                linewidths=2.0,
                depthshade=False,
                label="net center",
            )
            ax.plot(
                [net_center[0], target[0]],
                [net_center[1], target[1]],
                [net_center[2], target[2]],
                linestyle="--",
                color="#d62728",
                alpha=0.55,
            )

            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_zlim(*zlim)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=elev, azim=azim)
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_zlabel("Z (m)")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right")
            ax.set_title(
                "NetCapture checkpoint evaluation\n"
                f"step={t_idx:04d}  time={t_idx * dt:5.2f}s  "
                f"net-target={target_dist:5.3f}m"
            )

            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            writer.append_data(np.ascontiguousarray(rgba[..., :3]))

            if frame_no % 50 == 0 or frame_no == len(frame_indices) - 1:
                print(f"Rendering frame {frame_no + 1}/{len(frame_indices)}")
    finally:
        writer.close()
        plt.close(fig)

    print(f"Video saved to: {output_path}")
    return output_path


def main() -> None:
    args = _parse_args()
    video_path = render_trace(
        args.trace,
        args.output,
        stride=args.stride,
        fps=args.fps,
        width=args.width,
        height=args.height,
        elev=args.elev,
        azim=args.azim,
    )
    metadata_path = args.trace.expanduser().resolve().with_suffix(".json")
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        print(json.dumps(metadata.get("metrics", metadata), indent=2, ensure_ascii=False))
    print(video_path)


if __name__ == "__main__":
    main()
