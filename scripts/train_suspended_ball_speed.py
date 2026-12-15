"""Launch a matched suspended-ball MAPPO training run from a frozen reference."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('case')
    parser.add_argument('output', type=Path)
    parser.add_argument('--staged', action='store_true')
    parser.add_argument('--frames', type=int, default=196608)
    parser.add_argument('--envs', type=int, default=64)
    parser.add_argument('--seed', type=int, default=30102)
    parser.add_argument('--save-interval', type=int, default=12)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    profile = json.loads(args.manifest.read_text())[args.case]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, 'train.py', 'task=NetSuspendedBallDifferential', 'algo=mappo_net_gate',
               'headless=true', 'record_video=false', 'wandb.mode=offline',
               '+eval_at_start=false', 'eval_interval=-1', '+final_eval=false',
               f'seed={args.seed}', f'total_frames={args.frames}', f'task.env.num_envs={args.envs}',
               f'save_interval={args.save_interval}', 'console.train_interval=4',
               f'hydra.run.dir={output / "hydra"}', f'+metrics_path={output / "training.jsonl"}',
               f'task.high_speed_reward.enabled={str(args.staged).lower()}']
    command.extend(f'task.{key}={value}' for key, value in profile.items())
    if args.resume:
        command.append(f'resume={args.resume.resolve()}')
    (output/'command.json').write_text(json.dumps(command, indent=2)+'\n')
    env = dict(os.environ, WANDB_DIR=str(output))
    with (output/'run.log').open('w') as log:
        subprocess.run(command, cwd=Path(__file__).resolve().parent, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    checkpoints = list(output.glob('wandb/offline-run-*/files/checkpoint_final.pt'))
    if len(checkpoints) != 1:
        raise RuntimeError(f'Expected a single final checkpoint in {output}, found {len(checkpoints)}')
    (output/'checkpoint.json').write_text(json.dumps({'final': str(checkpoints[0].relative_to(output))}, indent=2)+'\n')


if __name__ == '__main__':
    main()
