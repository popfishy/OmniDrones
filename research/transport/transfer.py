"""Four-carrier transfer diagnostics, separate from the capture benchmark."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import shutil
import traceback

import numpy as np
import torch

from research.common.scenarios import SEED, sample
from research.transport.setup import configure
from research.common.runtime import config, initialize, rows, save_csv, start, write
from omni_drones import init_simulation_app


def assignments(phase, count, base):
    cases = []
    for index in range(count):
        case = sample(base + index, 4 if phase != 'empty' else 0, index)
        if phase != 'empty':
            case.update(offset=[0., 0.], mass=[.15, .2, .25][index // 3 % 3])
        if phase == 'matrix':
            case.update(route=2 + index // 9 % 3, reference_peak=[2., 3.5, 4.6][index // 9 % 3],
                        lateral_m=.04 if index // 27 else -.04)
        if phase == 'validation':
            random = np.random.default_rng(base + index + 100000)
            case.update(route=4, reference_peak=4.6, lateral_m=float(random.uniform(-.04, .04)),
                        mass=float(random.uniform(.15, .25)))
        case.update(target=[0., 4., 3.2], phase=phase)
        cases.append(case)
    return cases


@torch.no_grad()
def evaluate(env, cases, observer, phase, method, recording=None):
    env.eval()
    state = start(env, cases)
    print('RESET', env.net_center[0].tolist(), env.cube_position[0].tolist(), flush=True)
    ended = torch.zeros_like(env.released)
    settled = torch.zeros_like(ended)
    lost = torch.zeros_like(ended)
    initial_interruptions = torch.zeros_like(env.segment.interruptions)
    peak = torch.zeros_like(env.first_contact)
    errors = torch.zeros_like(peak)
    estimated = torch.zeros_like(peak)
    records = []
    if recording:
        recording(0, None, False)
    for tick in range(1, env.max_episode_length + 1):
        state['agents', 'action'] = env.action_spec.zero()
        state = env._step(state)
        position = env.route_tables[env.route, tick, 0]
        peak = torch.maximum(peak, env.net_velocity.norm(dim=-1))
        errors += (env.net_center - position).square().sum(-1)
        mark = {'matrix': 1100, 'validation': 1100, 'pickup': 825}.get(phase, 300)
        if tick == mark:
            settled = (env.segment.steps * env.dt >= .5) & ~ended
            initial_interruptions.copy_(env.segment.interruptions)
        if tick > mark:
            lost |= settled & (env.segment.interruptions > initial_interruptions)
        if mark - 75 <= tick < mark:
            estimated += (observer.disturbance - env.load_acceleration)[..., 2].sum(1) * env.controller.mass / (9.81 * 75)
        terminal = state['done'][:, 0] & ~ended
        if terminal.any():
            for row in rows(state, terminal):
                slot = row['slot']
                passed = (bool(row['stage_success']) and bool(settled[slot]) and not bool(lost[slot])
                          if phase != 'empty' else bool(row['timeout']) and not bool(row['contact'])
                          and row['terminal_error_m'] <= .3 and float(env.net_velocity[slot].norm()) <= .3)
                records.append(dict(**cases[slot], **row, method=method, settled=int(settled[slot]),
                                    lost=int(lost[slot]), tracking_rms_m=float((errors[slot] / tick).sqrt()),
                                    peak_speed=float(peak[slot]), estimated_kg=float(estimated[slot]) if tick >= mark else None,
                                    transport_pass=int(passed)))
            ended |= terminal
        if recording:
            recording(tick, records[0] if records else None, bool(terminal[0]))
        elif ended.all():
            break
    if not ended.all():
        raise RuntimeError('Missing terminal rows')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['empty', 'loaded', 'pickup', 'matrix', 'validation'])
    parser.add_argument('--method', choices=['lee', 'collective', 'outer', 'coordinated', 'unload', 'paired', 'brake', 'adaptive', 'approach', 'gain'], default='lee')
    parser.add_argument('--gain', type=float, choices=[1., 1.5, 2., 3.], default=1.)
    parser.add_argument('--gentle', action='store_true')
    parser.add_argument('--bias', type=float, choices=[0., .08, .15], default=0.)
    parser.add_argument('--lift', type=float, choices=[3.4, 3.55, 3.65], default=3.4)
    parser.add_argument('--count', type=int, default=9)
    parser.add_argument('--base', type=int, default=3100000)
    parser.add_argument('--ms', type=int, choices=[1, 2], default=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    name = f'{args.phase}-{args.method}-{args.ms}ms-{datetime.now().strftime("%H%M%S-%f")}'
    if shutil.disk_usage(args.output).free < 30 * 1024**3:
        raise RuntimeError('Insufficient disk space')
    os.environ['DISPLAY'] = ''
    cases = assignments(args.phase, args.count, args.base)
    if args.phase == 'validation' and (args.count != 60 or args.base < 3200000):
        parser.error('Use 60 new high-speed transport cases with base >= 3200000')
    if args.method == 'adaptive':
        if args.phase not in ('matrix', 'validation'):
            parser.error('Adaptive control requires a pickup matrix or validation')
        cases = [dict(case, unload=True, brake=args.bias, gentle=args.gentle, gain=args.gain) for case in cases]
    elif args.gentle:
        parser.error('--gentle requires adaptive control')
    if args.method == 'approach':
        if args.phase != 'matrix':
            parser.error('Compare pickup speeds only on development cases')
        cases = [dict(case, unload=True, brake=args.bias, gentle=gentle) for gentle in (False, True) for case in cases]
    if args.method == 'gain':
        if args.phase != 'matrix':
            parser.error('Compare gains only on development cases')
        cases = [dict(case, unload=True, brake=args.bias, gain=gain) for gain in (1., 1.5, 2., 3.)
                 for case in cases if case['mass'] == .25]
    if args.method == 'paired':
        cases = [dict(case, unload=enabled) for enabled in (False, True) for case in cases]
    if args.method == 'brake':
        if args.phase != 'matrix':
            parser.error('Braking requires matrix references')
        cases = [dict(case, unload=True, brake=value) for value in (0., .08, .15) for case in cases if case['mass'] == .25]
    cfg = config(args.ms, len(cases), SEED, retain_entry_normal=True)
    if args.phase == 'pickup':
        cfg.task.env.max_episode_length += 475
    if args.phase in ('matrix', 'validation'):
        cfg.task.env.max_episode_length = 3100
    app = init_simulation_app(cfg)
    try:
        env = initialize(cfg, cases)
        observer = configure(env, cases, args.phase, args.method, args.lift)
        records = evaluate(env, cases, observer, args.phase, args.method)
        save_csv(args.output / f'{name}.csv', records)
        write(args.output / f'{name}.json', dict(method=args.method, ms=args.ms, base=args.base,
              count=len(cases), phase=args.phase, lift=args.lift, bias=args.bias, gentle=args.gentle, gain=args.gain,
              passed=sum(row['transport_pass'] for row in records)))
        print('FINISHED', name, sum(row['transport_pass'] for row in records), flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    main()
