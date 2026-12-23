#!/usr/bin/env python3
"""Record a NetCapture checkpoint from the live Isaac Sim RTX camera."""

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
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--fps", type=float, default=None)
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
    name = (args.name or f"{checkpoint.stem}_seed{args.seed}") + '_isaac'
    video_path = output_dir / f"{name}.mp4"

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
        "--video-stride",
        str(args.stride),
    ]
    if args.fps is not None:
        evaluate_command.extend(["--video-fps", str(args.fps)])
    evaluate_command.extend(args.hydra_overrides)
    subprocess.run(evaluate_command, check=True, cwd=PROJECT_ROOT)
    if not video_path.is_file():
        raise RuntimeError(f"Evaluation finished without camera recording: {video_path}")
    print(f"Isaac Sim RTX video: {video_path}")


if __name__ == "__main__":
    main()
