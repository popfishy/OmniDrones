"""Run a manifest-defined suspended-ball suite with matched starts."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--case', action='append')
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--playback-speed', type=float, choices=(.8, 1.), default=.8)
    parser.add_argument('--fine', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--staged-reward', action='store_true')
    args = parser.parse_args()
    if args.video and args.batch != 1:
        parser.error('Video requires one environment')
    cases = json.loads(args.manifest.read_text())
    evaluator = Path(__file__).with_name('eval_net_suspended_ball.py')
    for name in args.case or cases:
        target = args.output/name
        target.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(evaluator), str(target), '--airframe', 'differential',
                   '--batch', str(args.batch), '--seed', str(args.seed)]
        overrides = dict(cases[name])
        if args.staged_reward:
            overrides['high_speed_reward.enabled'] = True
        if args.fine:
            overrides.update({'sim.dt': .008, 'env.max_episode_length': 2480})
        for key, value in overrides.items():
            command.extend(('--override', f'{key}={value}'))
        if args.video:
            command.extend(('--video', '--playback-speed', str(args.playback_speed)))
        if args.checkpoint:
            command.extend(('--checkpoint', str(args.checkpoint)))
        summary = target/'summary.json'
        summary.unlink(missing_ok=True)
        (target/'command.json').write_text(json.dumps(command, indent=2)+'\n')
        print(name, flush=True)
        with (target/'run.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not summary.is_file():
            raise RuntimeError(f'Simulator did not write {summary}')


if __name__ == '__main__':
    main()
