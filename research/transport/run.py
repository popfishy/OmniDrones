"""Compare model-based controllers on the original four-carrier net."""

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
import yaml

from research.common.scenarios import SEED, sample
from omni_drones.controllers.net_transport import TransportControl
from omni_drones.planning.net_routes import LEVELS, OPEN_CEILING_M, OPEN_CLEARANCE_M, OPEN_FIELD_M, plan_routes
from research.common.runtime import config, initialize, save_csv, write
from omni_drones import init_simulation_app
from research.transport.evaluation import LOAD_HEIGHT_OFFSET, evaluate
from research.transport.setup import configure


OUTPUT = Path('quality_reports') / (datetime.now().strftime('%y-%m-%d') + '-net_indi_transport')


def assignments(phase, count, base):
    cases = []
    for index in range(count):
        case = sample(base + index, 0 if phase == 'empty' else 4, index)
        random = np.random.default_rng(base + index + 100000)
        stratum = (base + index) // 3 % 20
        mass = (.15, .2, .25)[stratum % 3] if stratum < 15 else float(random.uniform(.15, .25))
        case.update(offset=[0., 0.], mass=mass, route=4 if phase != 'empty' else 2,
                    reference_peak=4.6 if phase == 'straight' else 0.,
                    lateral_m=float(random.uniform(-.04, .04)), target=[0., 4., 3.2], mirror=1 - 2 * (index // 3 % 2),
                    phase=phase, unload=True, brake=.08, gain=3.)
        cases.append(case)
    return cases


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    presets = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    presets.add_argument('--config', choices=['baseline', 'straight', 'turn', 's_curve'])
    selected, _ = presets.parse_known_args(argv)
    parser = argparse.ArgumentParser(description=__doc__, parents=[presets], allow_abbrev=False)
    parser.add_argument('phase', choices=['empty', 'pickup', 'straight', 'turn', 's'])
    parser.add_argument('--level', type=int, choices=range(len(LEVELS)), default=0)
    parser.add_argument('--method', choices=['lee', 'indi', 'allocated'], default='allocated')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--base', type=int, default=5100000)
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--ms', type=int, choices=[1, 2], default=2)
    parser.add_argument('--arena', choices=['legacy', 'open'], default='open')
    parser.add_argument('--response', type=float, default=1.)
    parser.add_argument('--share', type=float, default=1.)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--trace-scene', type=int)
    parser.add_argument('--unload-gain', type=float, default=3.)
    parser.add_argument('--brake', type=float, default=.08)
    parser.add_argument('--relief', type=float, default=0.)
    parser.add_argument('--attitude-feedback', type=float, default=.75)
    parser.add_argument('--tracking', type=float, default=0.)
    parser.add_argument('--net-tracking', type=float, default=0.)
    parser.add_argument('--feedforward', type=float, default=0.)
    parser.add_argument('--tilt', type=float, default=0.)
    parser.add_argument('--transition', type=float, default=.24)
    parser.add_argument('--sway-scale', type=float, default=1.)
    parser.add_argument('--lateral-trim', type=float, default=0.)
    parser.add_argument('--swing-damping', type=float, default=0.)
    parser.add_argument('--load-bank', type=float, default=0.)
    parser.add_argument('--preview', type=float, default=0.)
    parser.add_argument('--entry-hold', type=float, default=.35)
    parser.add_argument('--plateau', type=float, default=.56)
    parser.add_argument('--speed-margin', type=float, default=1.)
    parser.add_argument('--ramp-time', type=float, default=0.)
    parser.add_argument('--terminal-feedback', type=float, default=0.)
    parser.add_argument('--terminal-sway', type=float, default=0.)
    parser.add_argument('--tip-feedback', type=float, default=0.)
    parser.add_argument('--turn-feedforward', type=float, default=0.)
    parser.add_argument('--sway-reference', type=float, default=0.)
    parser.add_argument('--tether-reference', type=float, default=0.)
    parser.add_argument('--tip-preview', type=float, default=0., help='seconds of one-sided tip extension prediction')
    parser.add_argument('--route-brake-timing', action='store_true', help='bind adaptive braking to the selected route end')
    parser.add_argument('--independent', action='store_true')
    parser.add_argument('--qualification', type=Path)
    parser.add_argument('--record-scene', type=int)
    defaults = []
    if selected.config:
        folder = Path(__file__).with_name('configs')
        for name in dict.fromkeys(['baseline', selected.config]):
            preset = yaml.safe_load((folder / f'{name}.yaml').read_text())
            for key, value in preset['parameters'].items():
                defaults.append(f'--{key}={value}')
    args = parser.parse_args([*defaults, *argv])
    if selected.config and args.phase not in preset['phases']:
        parser.error(f'Preset {args.config} does not support {args.phase}')
    if args.record_scene is not None and not args.base <= args.record_scene < args.base + args.count:
        parser.error('Recording scene must be within the assigned batch')
    if args.count < 1 or not 0 <= args.response <= 1 or min(args.share, args.relief, args.unload_gain, args.brake,
                                                           args.tracking, args.net_tracking, args.feedforward) < 0:
        parser.error('Expected a positive batch size and nonnegative control gains, with response <= 1')
    if args.ramp_time and not 2.2 <= args.ramp_time <= 4.2:
        parser.error('Use a 2.2 to 4.2 s acceleration ramp')
    if (not .15 <= args.transition <= .8 or not -.06 <= args.tilt <= .06
            or not 0. <= args.sway_scale <= 1.5 or not 0. <= args.lateral_trim <= 25. or not 0. <= args.swing_damping <= 8.
            or not 0. <= args.preview <= .60 or not .15 <= args.entry_hold <= 1.50 or not 0. <= args.load_bank <= 1.5
            or not .56 <= args.plateau <= 1.25 or not 1. <= args.speed_margin <= 1.18
            or not 0. <= args.terminal_feedback <= 1.5
            or not 0. <= args.terminal_sway <= .4 or not 0. <= args.tip_feedback <= 2.5
            or not 0. <= args.turn_feedforward <= .4 or not 0. <= args.sway_reference <= 1.
            or not 0. <= args.tether_reference <= 1. or not 0. <= args.tip_preview <= .12):
        parser.error('Invalid bend transition or pitch gain')
    if args.tether_reference and (args.sway_reference or args.method != 'allocated' or args.arena != 'open'
                                  or args.phase not in ('turn', 's')):
        parser.error('Use the coordinated tether reference alone on open-arena allocated bends')
    if (args.independent or args.base >= 5200000) and args.record_scene is None:
        if not args.independent or args.base < 5200000 or args.count != 60 or args.phase not in ('straight', 'turn', 's'):
            parser.error('Independent transport requires --independent, base >= 5200000, and 60 assignments')
        if args.phase != 'straight' and args.level != 2:
            parser.error('Only the core bend difficulty is scored as an independent result')
        if args.qualification is None:
            parser.error('Supply the successful allocated development run JSON')
        from research.transport.analyze import load

        evidence, _ = load(args.qualification.with_suffix('.csv'))
        minimum = 30 if args.phase == 'straight' else 10
        if (evidence['phase'] != args.phase or evidence['level'] != args.level or evidence['method'] != 'allocated'
                or evidence['count'] < minimum or evidence['passed'] / evidence['count'] < .90
                or evidence['base'] >= 5200000 or evidence['ms'] != 2
                or evidence.get('arena', 'legacy') != args.arena or evidence.get('compact', 0.)):
            parser.error('Development evidence does not authorize this independent route')
        controls = ('response', 'share', 'attitude_feedback', 'relief', 'tracking', 'net_tracking', 'feedforward')
        trajectory = ('brake', 'unload_gain', 'tilt', 'transition')
        keys = (*controls, *trajectory) if args.method == 'allocated' else trajectory
        if (evidence.get('route_brake_timing', False) != args.route_brake_timing
                or any(evidence.get(key) != getattr(args, key) for key in keys) or any(
                evidence.get(key, default) != getattr(args, key)
                for key, default in [('entry_hold', .35), ('plateau', .56), ('speed_margin', 1.), ('ramp_time', 0.)]) or (args.method == 'allocated' and (
                evidence.get('sway_scale', 1.) != args.sway_scale or evidence.get('lateral_trim', 0.) != args.lateral_trim
                or evidence.get('swing_damping', 0.) != args.swing_damping or evidence.get('preview', 0.) != args.preview
                or evidence.get('load_bank', 0.) != args.load_bank or evidence.get('terminal_feedback', 0.) != args.terminal_feedback
                or evidence.get('terminal_sway', 0.) != args.terminal_sway
                or evidence.get('tip_feedback', 0.) != args.tip_feedback
                or evidence.get('turn_feedforward', 0.) != args.turn_feedforward
                or evidence.get('sway_reference', 0.) != args.sway_reference
                or evidence.get('tether_reference', 0.) != args.tether_reference
                or evidence.get('tip_preview', 0.) != args.tip_preview))):
            parser.error('Parameters must match the qualifying development configuration')
    return args


def main():
    if any(arg == '--suite' or arg.startswith('--suite=') for arg in sys.argv[1:]):
        from research.transport.gates import main as gate_main
        return gate_main()
    if any(arg == '--mode' or arg.startswith('--mode=') for arg in sys.argv[1:]):
        from research.transport.pure import main as pure_main
        return pure_main()
    args = parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(args.output).free < 30 * 1024**3:
        raise RuntimeError('Insufficient space for this run')
    cases = assignments(args.phase, args.count, args.base)
    for case in cases:
        case['gain'] = args.unload_gain
        case['brake'] = args.brake
    if args.record_scene is not None:
        cases = [case for case in cases if case['scene'] == args.record_scene]
    began = datetime.now().astimezone()
    name = f'{args.phase}-{args.method}-{args.ms}ms-{began.strftime("%H%M%S-%f")}'
    cfg = config(args.ms, len(cases), SEED, video=args.record_scene is not None, retain_entry_normal=True)
    cfg.task.sim.enable_scene_query_support = False
    cfg.task.env.max_episode_length = 3100
    minimum_clearance = 0.
    if args.arena == 'open':
        cfg.task.field_size = list(OPEN_FIELD_M)
        cfg.task.ceiling_m = OPEN_CEILING_M
        cfg.task.env.env_spacing = max(OPEN_FIELD_M) + 10.
        minimum_clearance = OPEN_CLEARANCE_M
    app = init_simulation_app(cfg)
    try:
        env = initialize(cfg, cases, camera=-10.8 if args.record_scene is not None else False)
        controller = TransportControl(env, args.method, args.response, args.share, args.relief, args.attitude_feedback,
                                      args.tracking, args.net_tracking, args.feedforward)
        controller.profile = args.profile
        controller.sway_scale = args.sway_scale
        controller.lateral_trim = args.lateral_trim
        controller.swing_damping = args.swing_damping
        controller.load_bank = args.load_bank
        controller.terminal_feedback = args.terminal_feedback
        controller.terminal_sway = args.terminal_sway
        controller.tip_feedback = args.tip_feedback
        controller.turn_feedforward = args.turn_feedforward
        controller.sway_reference = args.sway_reference
        controller.tip_preview = args.tip_preview
        controller.preview_ticks = round(args.preview / env.control_dt)
        configure(env, cases, 'empty' if args.phase == 'empty' else 'matrix', 'adaptive', 3.55,
                  follow_route_end=args.route_brake_timing)
        try:
            windows, checks = plan_routes(env, cases, args.phase, args.level, args.tilt, args.transition,
                                          args.entry_hold, args.plateau, args.speed_margin, args.ramp_time,
                                          minimum_clearance, controller, args.tether_reference)
        except ValueError as error:
            write(args.output / f'{name}-rejected.json', dict(vars(args), output=str(args.output), planned=len(cases),
                                                            qualification=str(args.qualification) if args.qualification else None,
                                                            reason=str(error), started=began.isoformat()))
            raise
        if args.record_scene is not None:
            from research.transport.record import record
            result = record(env, cases, controller, args.phase, windows, args.output / f'{name}-{args.record_scene}.mp4')
        else:
            trace = []
            result = evaluate(env, cases, controller, args.phase, windows, trace_scene=args.trace_scene, trace=trace)
        save_csv(args.output / f'{name}.csv', result)
        latency = np.percentile(controller.latency, [50, 95, 99]).tolist() if controller.latency else None
        write(args.output / f'{name}.json', dict(vars(args), output=str(args.output), seed=SEED,
                                               qualification=str(args.qualification) if args.qualification else None,
                                               latency_ms=latency, windows=windows, reference_audit=checks,
                                               field_m=list(cfg.task.field_size), ceiling_m=float(cfg.task.ceiling_m),
                                               min_reference_margin_m=minimum_clearance, env_spacing_m=float(cfg.env.env_spacing),
                                               started=began.isoformat(), finished=datetime.now().astimezone().isoformat(),
                                               aircraft_mass_kg=float(env.controller.mass),
                                               rotor_force_limits_n=env.controller.max_thrusts.tolist(),
                                               calibrated_inertia_kg_m2=controller.flight.inertia.tolist(),
                                               net_mass_kg=controller.net_mass, rope_mass_kg=controller.rope_mass,
                                               controller_period_s=env.control_dt,
                                               load_reference_offset_m=LOAD_HEIGHT_OFFSET,
                                               passed=sum(row['transport_pass'] for row in result)))
        print('COMPLETE', name, sum(row['transport_pass'] for row in result), '/', len(result), flush=True)
        if args.trace_scene is not None and args.record_scene is None and trace:
            fields = ['seconds'] + [f'{name}_{axis}' for name in ('reference', 'net', 'payload', 'payload_vel') for axis in 'xyz']
            fields += [f'{name}_{corner}' for name in ('force_bias_z', 'target_force', 'estimate_force', 'tip', 'physical_force') for corner in range(4)]
            save_csv(args.output / f'{name}-trace-{args.trace_scene}.csv',
                     [dict(slot=tick, **dict(zip(fields, entry))) for tick, entry in enumerate(trace)])
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    main()
