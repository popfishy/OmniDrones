"""Four-carrier transfer diagnostics, separate from the capture benchmark."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import shutil
import traceback

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from net_domains import SEED, sample
from net_unload import unload
from net_runtime import config, initialize, rows, save_csv, start, write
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


class Observer:
    def __init__(self, env):
        self.env = env
        self.previous = torch.zeros_like(env.formation)
        self.thrust = torch.zeros_like(env.formation)
        self.disturbance = env.load_acceleration.clone()
        self.last = torch.zeros_like(env.formation)
        self.fraction = 1 - np.exp(-2 * np.pi * 5 * env.control_dt)

    def record(self):
        env = self.env
        self.thrust += env.drone.up * env.drone.thrusts[..., 2].sum(-1, keepdim=True) / env.substeps

    def estimate(self):
        env = self.env
        velocity = env.drone.get_velocities(clone=True)[..., :3]
        observed = self.thrust / env.controller.mass - (velocity - self.previous) / env.control_dt
        observed[..., 2] -= 9.81
        valid = env.progress_buf[:, None, None] > 0
        self.disturbance.lerp_(torch.where(valid, observed, env.load_acceleration), self.fraction)
        self.previous.copy_(velocity)
        self.thrust.zero_()
        return self.disturbance - env.load_acceleration

    def correction(self, mode):
        change = self.estimate()
        collective = change.mean(1, keepdim=True)
        differential = change - collective
        if mode == 'collective':
            change = collective.expand_as(change)
        elif mode == 'coordinated':
            change = collective + .35 * differential
        self.last.lerp_(change.clamp(-1., 1.), .2)
        return self.last * .5


def configure(env, cases, phase, method, lift=3.4, follow_route_end=False):
    env.group.record_dynamics = True
    env.alignment.zero_()
    if phase != 'empty':
        height = float(env.route_tables[2, 0, 0, 2])
        table = env.route_tables[2]
        hold = table[350].cpu().numpy()
        for case in cases:
            extent = np.array(case['dimensions'])[0] / 2
            if case['shape'] != 'sphere':
                rotation = Rotation.from_euler('xyz', case['rpy'], degrees=True).as_matrix()
                extent = abs(rotation[2]) @ np.asarray(case['dimensions']) / 2
            case['target'] = ([float(hold[0, 0]), case.get('lateral_m', 0.), float(3.10 + extent)] if phase != 'loaded' else
                              [-10.8, 0., float(height + extent + .042)])
        if phase == 'loaded':
            env.gravity_comp.zero_()
        elif phase in ('matrix', 'validation'):
            matrix_routes(env, hold, lift, any(case.get('gentle') for case in cases))
            for case in cases:
                if case.get('gentle'):
                    case['route'] += 3
        else:
            from scipy.interpolate import BPoly
            times = np.arange(0, env.max_episode_length + 1) * env.control_dt
            rise = hold.copy()
            rise[0, 2] = 3.48
            knots = [2.8, 3.4, 5.4, 6.6, 9.5]
            states = [hold, hold, rise, rise, table[round(5.7/.008)].cpu().numpy()]
            curve = BPoly.from_derivatives(knots, states)
            delay = round(3.8 / env.control_dt)
            table[350 + delay:] = table[350:-delay].clone()
            env.route_formations[2, delay:] = env.route_formations[2, :-delay].clone()
            env.route_end[2] += delay * env.control_dt
            env.route_mid[2] += delay * env.control_dt
            selected = (times >= knots[0]) & (times < knots[-1])
            table[350:350 + sum(selected)] = table.new_tensor(np.stack([curve(times[selected], nu=order) for order in range(3)], axis=1))
    observer = Observer(env)
    previous = env.formation.new_zeros((len(cases), 4))
    gains = env.formation.new_tensor([case.get('gain', 1.) if case.get('unload', method == 'unload') else 0.
                                      for case in cases])
    braking = env.formation.new_tensor([case.get('brake', 0.) for case in cases])
    inferred = torch.zeros_like(braking)
    limits = env.route_end[env.formation.new_tensor([case['route'] for case in cases]).long()]
    control = env._apply_control
    physics = env._apply_payload_forces

    def apply_control():
        if not env.resetting:
            correction = observer.correction(method)
            if method in ('outer', 'coordinated', 'collective'):
                env.feedforward.add_(correction)
            if method in ('unload', 'paired', 'brake', 'adaptive', 'approach', 'gain') and hasattr(env.group, 'relative_tip'):
                tension_proxy = env.group.relative_tip.norm(dim=-1)
                elapsed = env.progress_buf * env.control_dt - env.first_contact
                env.feedforward[..., 2] -= unload(tension_proxy, previous, elapsed, env.released, gains, env.control_dt)
            if method in ('brake', 'adaptive', 'approach', 'gain'):
                now = env.progress_buf * env.control_dt
                valid = (now >= 8.2) & (now < 8.8) & (env.segment.steps * env.dt >= .5)
                inferred.add_(valid * (observer.disturbance - env.load_acceleration)[..., 2].sum(1)
                              * env.controller.mass / (9.81 * 75))
                amplitude = braking * ((inferred - .21) / .03).clamp(0., 1.)
                route_end = env.route_end[env.route] if follow_route_end else limits
                phase_in = ((now - route_end + 4.6) / 1.5).clamp(0., 1.)
                phase_out = ((now - route_end + 1.5) / 1.5).clamp(0., 1.)
                def ramp(phase):
                    return torch.stack((phase**3 * (10 - 15 * phase + 6 * phase**2),
                                        30 * phase**2 * (1 - phase)**2 / 1.5,
                                        60 * phase * (1 - phase) * (1 - 2 * phase) / 1.5**2))
                changes = (ramp(phase_in) - ramp(phase_out)) * amplitude
                for target, delta in zip((env.command_position, env.command_velocity, env.feedforward), changes):
                    target[..., 2] += delta[:, None] * env.formation[..., 0] / .625
        control()

    def payload():
        observer.record()
        physics()

    env._apply_control = apply_control
    env._apply_payload_forces = payload
    return observer


def matrix_routes(env, hold, lift, gentle=False):
    from scipy.interpolate import BPoly
    times = np.arange(env.max_episode_length + 1) * env.control_dt
    tables, ends, middles = [], [], []
    for index, speed in enumerate((2., 3.5, 4.6) * (2 if gentle else 1)):
        rise = hold.copy()
        rise[0, 2] = lift
        rise[1:] = 0.
        start = 8.8
        ramp = 3.8
        cruise = (10.8 - rise[0, 0]) / speed - ramp
        entry = rise.copy()
        entry[0, 0] += speed * ramp / 2
        entry[1] = [speed, 0., 0.]
        exit_state = entry.copy()
        exit_state[0, 0] += cruise * speed
        stop = rise.copy()
        stop[0] = [10.8, 0., 3.65]
        end = start + ramp * 2 + cruise
        curve = BPoly.from_derivatives([2.8, 3.4, 7.4, start, start + ramp, start + ramp + cruise, end],
                                       [hold, hold, rise, rise, entry, exit_state, stop])
        if index >= 3:
            approach = rise.copy()
            approach[0, 2] = 3.01
            approach[1, 2] = .20
            curve = BPoly.from_derivatives([2.8, 4.6, 7.8, start, start + ramp, start + ramp + cruise, end],
                                            [hold, approach, rise, rise, entry, exit_state, stop])
        values = np.stack([curve(times.clip(2.8, end), nu=order) for order in range(3)], axis=1)
        values[:350] = env.route_tables[2, :350].cpu().numpy()
        tables.append(values)
        ends.append(end)
        middles.append((start + end) / 2)
    tensor = env.formation.new_tensor
    env.route_tables = torch.cat((env.route_tables[:2], tensor(np.stack(tables))))
    selected = [0, 1] + [2] * len(tables)
    env.route_formations = env.route_formations[selected].clone()
    env.route_formations[2:] = env.route_formations[2, 0].clone()
    env.route_end = torch.cat((env.route_end[:2], tensor(ends)))
    env.route_mid = torch.cat((env.route_mid[:2], tensor(middles)))
    env.route_gains = env.route_gains[selected]
    env.alignment = env.alignment[selected]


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
