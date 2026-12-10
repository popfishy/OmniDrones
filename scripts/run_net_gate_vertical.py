"""Evaluate or record a high-vertical-speed NetGate flight profile."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from run_net_gate_maneuvers import ROOT, execute


PROFILES = {
    'A12': ('climb', 1.20, 1.00, 15., 0., 1.20),
    'A15': ('climb', 1.50, 1.00, 15., 0., 1.20),
    'B13': ('reversal', 1.30, 1.00, 15., 0., 1.20),
    'B16': ('reversal', 1.60, 1.30, 15., 0., 1.30),
    'C16': ('combined', 1.60, 1.00, 15., 12., 1.20),
    'C18': ('combined', 1.80, 1.00, 15., 12., 1.20),
    'C20': ('combined', 2.00, 1.00, 15., 12., 1.25),
    'C20_short': ('combined', 2.00, 1.00, 15., 12., 1.25),
    'C20_high_pitch': ('combined', 2.00, 1.00, 34., 12., 1.25),
    'C20_high_roll': ('combined', 2.00, 1.00, 15., 30., 1.25),
    'C20_high_bank': ('combined', 2.00, 1.00, 34., 30., 1.25),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--profile', choices=PROFILES, nargs='+', required=True)
    parser.add_argument('--payload', choices=('empty', 'loaded'), nargs='+', default=['empty', 'loaded'])
    parser.add_argument('--stage', choices=('dev', 'holdout', 'video'), required=True)
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument('--equal', action='store_true')
    methods.add_argument('--old', action='store_true')
    parser.add_argument('--checkpoint', type=Path, help='evaluate a custom frozen MAPPO checkpoint')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--override', action='append', default=[])
    parser.add_argument('--skip-existing', action='store_true', help='reuse runs with the same archived command')
    args = parser.parse_args()
    if args.checkpoint and (args.equal or args.old):
        parser.error('--checkpoint cannot be combined with --equal or --old')
    seed = args.seed if args.seed is not None else (97531 if args.stage == 'dev' else 99000)
    for label in args.profile:
        for payload in args.payload:
            task = 'NetGateTrajectoryVertical' + ('Loaded' if payload == 'loaded' else '')
            policy = 'zero'
            method = 'equal' if args.equal else 'zero'
            if args.old:
                policy = ROOT / f'quality_reports/26-12-04-net_gate_maneuvers/training/{payload}/checkpoint.pt'
                method = 'old'
            if args.checkpoint:
                policy = args.checkpoint.resolve(strict=True)
                method = 'custom'
            folder = args.output.resolve() / args.stage / label / payload / method
            folder.mkdir(parents=True, exist_ok=True)
            stage = 'development' if args.stage == 'dev' else 'holdout'
            batch = 20 if args.stage == 'holdout' else 1
            command = [sys.executable, 'scripts/eval_net_gate.py', str(policy), str(folder), '--task', task,
                       '--suite', stage, '--episodes', str(batch), '--batch', str(batch), '--first-seed', str(seed)]
            for item in [*profile_overrides(label, args.equal), *args.override]:
                command += ['--task-override', item]
            if args.stage == 'dev':
                command += ['--trace']
            if args.stage == 'video':
                command += ['--video-seed', str(seed)]
            marker = folder / (f'video_{seed}.json' if args.stage == 'video' else f'{stage}.json')
            if args.skip_existing and marker.is_file():
                archived = json.loads((folder / 'command.json').read_text())
                if archived[1:] != command[1:]:
                    raise ValueError(f'Existing result used a different command in {folder}')
                expected_files = [marker.with_suffix('.csv'), folder / 'reference.csv', folder / 'trajectory.json']
                if args.stage in ('video', 'dev'):
                    expected_files.append(marker.with_name(f'{marker.stem}_trace.csv'))
                if args.stage == 'video':
                    expected_files.append(folder / f'episode_{seed}.mp4')
                missing = [path.name for path in expected_files if not path.is_file()]
                if missing:
                    raise ValueError(f'Existing result is missing {missing} in {folder}')
                if policy != 'zero':
                    checkpoint_hash = hashlib.sha256(policy.read_bytes()).hexdigest()
                    if json.loads(marker.read_text())['checkpoint_sha256'] != checkpoint_hash:
                        raise ValueError(f'Existing result used a different checkpoint in {folder}')
                continue
            # Invalidate the previous completion record before overwriting its artifacts.
            marker.unlink(missing_ok=True)
            execute(command, folder, retries=2, expected=marker, cwd=ROOT)


def profile_overrides(label, equal=False):
    kind, climb, descent, pitch, roll, ramp = PROFILES[label]
    profile = {'kind': kind, 'climb_m_s': climb, 'descent_m_s': descent, 'ramp_s': ramp,
               'pitch_deg': 0. if equal else pitch, 'roll_deg': 0. if equal else roll}
    if label == 'C20_short':
        profile['hold_s'] = 0.48
    return [f'trajectory.generated.{key}={value}' for key, value in profile.items()]


if __name__ == '__main__':
    main()
