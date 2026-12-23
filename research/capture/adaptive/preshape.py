"""Development-only comparison of pre-contact reference and compliant unloading."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import traceback

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from research.common.runtime import config, save_csv, write
from omni_drones.controllers.net_unload import unload
from omni_drones import init_simulation_app
from research.capture.adaptive.stability import SLIP, WEIGHT, SEED, assignments, diagnostics, evaluate, initialize, load, summarize


def projected_extent(case):
    half = np.asarray(case['dimensions']) / 2
    if case['shape'] == 'sphere':
        return half[0]
    rotation = Rotation.from_euler('xyz', case['rpy'], degrees=True).as_matrix()
    return np.abs(rotation[2]) @ half


def prepare(env, cases, settings):
    from omni_drones.planning.timed_trajectory import formation_profile

    tensor = env.formation.new_tensor
    seconds = np.arange(env.max_episode_length + 1) * env.control_dt
    mid = float(env.route_mid[2])
    profile = formation_profile(seconds, (mid - 1.1, mid - .28), (mid + .28, mid + 1.25), .5)
    profile[:, 0] -= 1.
    pulse = tensor(-2 * profile)
    offsets = []
    for case in cases:
        fraction, _ = settings[case['variant']]
        height = float(np.clip((.20 - projected_extent(case)) * fraction, -.085, .045))
        case['height_change_m'] = height
        offsets.append(height)
    correction = tensor(offsets)
    gains = tensor([settings[case['variant']][1] if case['route'] else 0. for case in cases])
    previous = torch.zeros_like(env.formation[..., 0])
    reference = env._reference
    control = env._apply_control

    def preshape(step):
        result = reference(step)
        result[..., 2] += pulse[step] * correction[:, None]
        return result

    def adjusted_control():
        if not env.resetting and hasattr(env.group, 'relative_tip'):
            tip = env.group.relative_tip.norm(dim=-1)
            elapsed = env.progress_buf * env.control_dt - env.first_contact
            env.feedforward[..., 2] -= unload(tip, previous, elapsed, env.released, gains, env.control_dt)
        control()

    env._reference = preshape
    env._apply_control = adjusted_control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--transport', type=Path, required=True)
    parser.add_argument('--count', type=int, default=24)
    parser.add_argument('--base', type=int, default=3400000)
    parser.add_argument('--ms', type=int, choices=[1, 2], default=2)
    parser.add_argument('--interventions', action='store_true')
    args = parser.parse_args()
    evidence = json.loads(args.transport.read_text())
    if evidence['phase'] != 'validation' or evidence['count'] != 60 or evidence['passed'] < 54 or evidence['ms'] != args.ms:
        parser.error('Independent preloaded transport gate not met')
    args.output.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(args.output).free < 30 * 1024**3:
        raise RuntimeError('Insufficient disk space')
    os.environ['DISPLAY'] = ''
    settings = [(0., False), (.5, False), (1., False), (0., True), (.5, True)]
    variants = [({}, SLIP) for _ in settings]
    if args.interventions:
        settings = [(.5, gain) for gain in (1., 1.5, 2., 3., 3., 3.)]
        variants = [({}, SLIP) for _ in settings[:4]] + [({}, dict(SLIP, smooth='z')),
                                                         ({'mid_vz_m_s': .15}, SLIP)]
    cases = assignments(args.base, args.count, False, variants)
    name = f'dev-{args.base}-{args.ms}ms-{datetime.now().strftime("%H%M%S-%f")}'
    cfg = config(args.ms, len(cases), SEED, retain_entry_normal=True)
    app = init_simulation_app(cfg)
    try:
        env = initialize(cfg, cases, variants)
        prepare(env, cases, settings)
        fields, info = diagnostics(env)
        policy, frames = load(cfg, env, WEIGHT)
        records = evaluate(env, cases, policy.actor)
        values = info.tolist()
        for row in records:
            row.update(zip(fields, values[row['slot']]))
        save_csv(args.output / f'{name}.csv', records)
        write(args.output / f'{name}.json', dict(settings=settings, variants=variants, frames=frames, weight=str(WEIGHT),
              physics_ms=args.ms, base=args.base, count=args.count, transport=str(args.transport)))
        summarize(records)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    main()
