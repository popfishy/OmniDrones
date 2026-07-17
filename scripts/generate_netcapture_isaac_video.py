#!/usr/bin/env python3
"""Generate an Isaac Sim RTX video from a NetCapture checkpoint.

This wrapper intentionally launches two sequential Isaac Sim processes:

1. Direct-GPU PhysX evaluation with rendering disabled, exporting a pose trace.
2. Render-only USD replay with no PhysX stepping, capturing RTX RGB frames.

Keeping the two lifecycles separate avoids invalidating the training physics
tensor views when the renderer/Replicator stack starts.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load a NetCapture checkpoint and generate an Isaac RTX MP4."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "netcapture_eval",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--name", default=None)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--rt-subframes", type=int, default=2)
    parser.add_argument("--camera-scale", type=float, default=1.75)
    parser.add_argument("--focal-length", type=float, default=35.0)
    parser.add_argument(
        "hydra_overrides",
        nargs="*",
        help="Optional evaluation Hydra overrides.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or f"{checkpoint.stem}_seed{args.seed}"
    trace_path = output_dir / f"{name}.npz"
    video_path = output_dir / f"{name}_isaac.mp4"

    evaluate_command = [
        sys.executable,
        str(SCRIPT_DIR / "eval_netcapture_checkpoint.py"),
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(output_dir),
        "--seed",
        str(args.seed),
        "--max-steps",
        str(args.max_steps),
        "--name",
        name,
        "--trace-only",
        *args.hydra_overrides,
    ]
    print("[1/2] Running headless PhysX checkpoint evaluation", flush=True)
    subprocess.run(evaluate_command, check=True, cwd=PROJECT_ROOT)
    if not trace_path.is_file():
        raise RuntimeError(f"Evaluation finished without trace: {trace_path}")

    render_command = [
        sys.executable,
        str(SCRIPT_DIR / "render_netcapture_trace_isaac.py"),
        str(trace_path),
        "--output",
        str(video_path),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--stride",
        str(args.stride),
        "--rt-subframes",
        str(args.rt_subframes),
        "--camera-scale",
        str(args.camera_scale),
        "--focal-length",
        str(args.focal_length),
    ]
    if args.fps is not None:
        render_command.extend(["--fps", str(args.fps)])
    print("[2/2] Replaying trace in Isaac Sim RTX", flush=True)
    subprocess.run(render_command, check=True, cwd=PROJECT_ROOT)
    print(f"Isaac Sim RTX video: {video_path}")


if __name__ == "__main__":
    main()
