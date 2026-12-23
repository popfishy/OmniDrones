"""Stage 5 paired control experiments with fixed policy and unchanged scoring."""

import argparse
from collections import Counter
import shutil
import traceback

import numpy as np
import torch
from omegaconf import OmegaConf

from research.common.scenarios import SEED, sample
from omni_drones.controllers.net_slip_feedback import SLIP, SlipFeedback
from research.common.runtime import ROOT, ROUTES, config, save_csv, write
from omni_drones import init_simulation_app
from research.capture.generalization.run import ORIGINAL, OUT, evaluate, load


RESULTS = ROOT / 'quality_reports/26-12-22-stage5_stability'
WEIGHT = OUT / 'best.pt'


def candidates(experiment):
    if experiment == 'baseline':
        return [({}, {})]
    if experiment == 'feedback':
        return [({}, SLIP)]
    if experiment == 'validate':
        return [({}, {}), ({}, SLIP), ({'mid_vx_m_s': 4.49}, SLIP),
                ({'mid_vx_m_s': 4.49}, dict(SLIP, damp=20.)), ({}, dict(SLIP, damp=20.))]
    if experiment == 'launch':
        return [({}, {}), ({}, SLIP), *[({}, dict(SLIP, smooth=axes)) for axes in ['z', 'xy', 'xyz']],
                ({'mid_vx_m_s': 4.49}, dict(SLIP, smooth='z'))]
    if experiment == 'brake':
        return [({}, dict(SLIP, smooth='z', late=late, damp=damp))
                for late in [0., 25., 60.] for damp in [0., 20.]]
    if experiment == 'approach':
        return [({}, {}), ({}, SLIP), ({}, dict(SLIP, smooth=True)),
                *[({'mid_height_m': height}, dict(SLIP, smooth=True)) for height in [3.22, 3.23, 3.25]]]
    if experiment == 'slip':
        return [({}, {}), *[({}, {'balance': gain, 'lead': .05, 'drop': drop, 'duration': duration,
                                  'start': .056, 'ramp': .16, 'adaptive': True})
                            for gain in [40., 90., 170.] for drop, duration in [(2., .42), (3.5, .42), (5., .42),
                                                                                  (4., .34), (4., .52)]]]
    if experiment == 'cushion':
        return [({'mid_height_m': height}, {'balance': gain, 'lead': .06, 'drop': drop, 'duration': .46,
                                           'start': .06, 'ramp': .16})
                for height in [3.24, 3.275] for gain in [0., 85.] for drop in [0., 3., 6., 9.]]
    if experiment == 'pocket':
        return [({'mid_height_m': height, 'pitch_deg': pitch}, {'balance': 60., 'lead': .05,
                'duration': .45, 'drop': 4., 'start': .07, 'ramp': .16})
                for pitch in [-8., -4., 0., 4.] for height in [3.19, 3.22, 3.25, 3.28]]
    if experiment == 'servo':
        return [({'mid_height_m': height}, {'balance': gain, 'lead': lead})
                for height in [3.24, 3.215] for gain, lead in [(0., 0.), (50., .04), (100., .04), (200., .04),
                    (100., .10), (200., .10), (300., .10), (400., .05)]]
    if experiment == 'entry':
        return [({'mid_height_m': height, 'mid_vz_m_s': vertical}, {})
                for height in (3.21, 3.24, 3.27, 3.30) for vertical in (-.35, 0., .35, .70)]
    if experiment == 'yield':
        return [({}, {'advance': advance, 'pitch': pitch, 'duration': duration})
                for advance in (.0, -3., -6., -9.) for pitch, duration in ((0., .32), (2., .32), (4., .32), (2., .5))]
    if experiment == 'probe':
        return [({}, {}), *[({key: value}, {}) for key, values in (
            ('mid_height_m', [3.18, 3.21, 3.27, 3.30]), ('pitch_deg', [-3., 7.]),
            ('length_scale', [.85, 1.12]), ('width_scale', [.85, 1.12])) for value in values],
            *[({}, {'drop': value}) for value in [2., 4.]],
            *[({}, {'pitch': value}) for value in [-3., 3.]]]
    raise ValueError(experiment)


def assignments(base, count, regression, variants):
    cases = [sample(base + idx, 5, idx) for idx in range(count)]
    for group, size in [(0, 20), (-1, 16)] if regression else []:
        for idx in range(size):
            cases.append(sample(base + len(cases), group, idx))
    return [dict(case, variant=variant, route=variant + 2 if case['route'] else 0)
            for variant in range(len(variants)) for case in cases]


def initialize(cfg, cases, variants, camera=False):
    from omni_drones.envs.transport.net_domain_env import _DomainNet

    class _Stability(_DomainNet):
        def _reference(self, step):
            reference = super()._reference(step)
            return reference + self.fade[step, :, None] * self.launch_shift[:, None]

        def _reset_idx(self, ids):
            super()._reset_idx(ids)
            self.feedback.reset(ids)

        def _apply_control(self):
            if not self.resetting:
                elapsed = self.progress_buf * self.control_dt - self.first_contact
                slip = self.net_velocity[:, 0] - self.cube_velocity[:, 0]
                tip = self.group.relative_tip.norm(dim=-1) if hasattr(self.group, 'relative_tip') else self.feedback.previous
                self.feedback.apply(self.feedforward, elapsed, self.released, slip, tip)
            super()._apply_control()

    env = _Stability(cfg, cases, camera=camera)
    env.enable_render(False)
    env.set_seed(SEED)
    routes = [OmegaConf.merge(cfg.task, route) for route in ROUTES]
    env.set_routes(routes[:2] + [OmegaConf.merge(routes[2], {'trajectory': route}) for route, control in variants])
    controls = [variants[row['variant']][1] if row['route'] else {} for row in cases]
    env.feedback = SlipFeedback(env.formation, controls, env.control_dt)
    env.group.record_dynamics = True
    phase = np.minimum(1., np.arange(env.max_episode_length + 1) * env.control_dt / 2.4)
    env.fade = env.formation.new_tensor(np.column_stack((1 - phase**3 * (10 - 15 * phase + 6 * phase**2),
        -30 * phase**2 * (1 - phase)**2 / 2.4, -60 * phase * (1 - phase) * (1 - 2 * phase) / 2.4**2)))
    env.launch_shift = env.formation.new_tensor([[*case['offset'], case['dz']] for case in cases])
    env.launch_shift *= env.formation.new_tensor([[axis in ('xyz' if item.get('smooth') is True else item.get('smooth', ''))
                                                  for axis in 'xyz'] for item in controls])
    return env


def diagnostics(env):
    env.group.record_dynamics = True
    env.group.collect_coupling_load = True
    fields = ('first_dx', 'first_dz', 'first_vz', 'front_z', 'rear_z', 'slip_x_80ms', 'slip_z_80ms',
              'peak_tip0', 'peak_tip1', 'peak_tip2', 'peak_tip3', 'sat0_ms', 'sat1_ms', 'sat2_ms', 'sat3_ms', 'sat_first_s')
    info = env.formation.new_zeros((env.num_envs, len(fields)))

    def probe(center, rotation, velocity, omega, nodes, speeds, force, torque, reaction, depth, compensation):
        now = env.progress_buf * env.control_dt + (env.physics_tick + 1) * env.dt
        age = now - env.first_contact
        valid = env.released & ~env.depth_stop & ~env.failures.any(1) & (age <= .4)
        height = nodes[:, env.group.corner_indices, 2] - center[:, 2:3]
        shift = center - nodes.mean(1)
        relative = speeds.mean(1) - velocity
        first = torch.column_stack((shift[:, 0], shift[:, 2], relative[:, 2],
                                    height[:, 1::2].mean(1), height[:, ::2].mean(1)))
        info[:, :5] = torch.where((valid & (age == 0))[:, None], first, info[:, :5])
        info[:, 5:7] = torch.where((valid & ((age - .08).abs() < env.dt / 2))[:, None], relative[:, ::2], info[:, 5:7])
        tip = env.group.relative_tip.norm(dim=-1)
        info[:, 7:11] = torch.maximum(info[:, 7:11], tip * valid[:, None])
        saturated = env.group.last_coupling_saturated & valid[:, None]
        info[:, 11:15] += saturated * (env.dt * 1000)
        info[:, 15] = torch.where(saturated.any(1) & (info[:, 15] == 0.), now, info[:, 15])

    env.probe = probe
    return fields, info


def summarize(records):
    for variant in sorted(set(row['variant'] for row in records)):
        group = [row for row in records if row['variant'] == variant and row['stage'] == 5]
        wins = Counter(row['shape'] for row in group if row['passed'])
        failures = Counter(key[5:] for row in group for key in row if key.startswith('fail_') and row[key])
        print('RESULT', variant, sum(wins.values()), dict(wins), dict(failures), 'fast',
              sum(row['contact_speed_m_s'] > 4.5 for row in group), flush=True)


def run(args):
    variants = candidates(args.experiment)
    cases = assignments(args.base, args.count, args.regression, variants)
    RESULTS.mkdir(exist_ok=True)
    weight = ORIGINAL if args.original else WEIGHT
    name = f"{args.experiment}-{'original-' if args.original else ''}{args.base}-{args.ms}ms"
    output = RESULTS / f'{name}.csv'
    assert not output.exists() and shutil.disk_usage(RESULTS).free > 30 * 1024**3
    cfg = config(args.ms, len(cases), SEED, retain_entry_normal=True)
    app = init_simulation_app(cfg)
    try:
        env = initialize(cfg, cases, variants)
        fields, info = diagnostics(env)
        policy, frames = load(cfg, env, weight)
        records = evaluate(env, cases, policy.actor)
        values = info.tolist()
        for row in records:
            row.update(zip(fields, values[row['slot']]))
        save_csv(output, records)
        write(RESULTS / f'{name}.json', dict(variants=variants, weight=str(weight.relative_to(ROOT)), frames=frames,
              physics_ms=args.ms, base=args.base, joint=args.count, regression=args.regression))
        summarize(records)
        print('COMPLETE', name, flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment')
    parser.add_argument('--base', type=int, default=2600000)
    parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--regression', action='store_true')
    parser.add_argument('--original', action='store_true')
    parser.add_argument('--ms', type=int, choices=[1, 2], default=2)
    run(parser.parse_args())
