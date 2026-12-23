"""Compare model-based controllers on the original four-carrier net."""

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import traceback

import numpy as np
from scipy.interpolate import BPoly
import torch

from net_domains import SEED, sample
from net_transport_control import TransportControl
from net_transport_routes import LEVELS, OPEN_CEILING_M, OPEN_CLEARANCE_M, OPEN_FIELD_M, audit, bend
from net_runtime import config, initialize, rows, save_csv, start, write
from omni_drones import init_simulation_app
from run_net_transfer import configure


OUTPUT = Path('quality_reports') / (datetime.now().strftime('%y-%m-%d') + '-net_indi_transport')
SETTLED_S = 8.8
LOAD_HEIGHT_OFFSET = -.27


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


def stationary_tail(env, phase):
    times = np.arange(env.max_episode_length + 1) * env.control_dt
    if phase == 'empty':
        hold = env.route_tables[2, 350].cpu().numpy().copy()
        final = hold.copy()
        final[1:] = 0.
        final[0, :2] += [.55, .25]
        curve = BPoly.from_derivatives([2.8, 5.8, 8.8], [hold, final, final])
        env.route_tables[2, 350:] = env.formation.new_tensor(np.stack([curve(times[350:].clip(2.8, 8.8), nu=order) for order in range(3)], axis=1))
        env.route_formations[2] = env.route_formations[2, 0].clone()
        env.alignment.zero_()
    elif phase == 'pickup':
        index = round(SETTLED_S / env.control_dt)
        env.route_tables[4, index + 1:] = env.route_tables[4, index].clone()
    if phase in ('empty', 'pickup'):
        env.route_end[:] = {'empty': 12.4, 'pickup': 10.8}[phase]


def plan_routes(env, cases, phase, level, tilt=0., transition=.24, entry_hold=.35, plateau=.56,
                speed_margin=1., ramp_time=0., minimum_clearance=0., controller=None, tether_reference=0.):
    def preflight(table, adjustments=None, offset=None):
        return audit(table, env.cfg.task.field_size, env.cfg.task.ceiling_m,
                     env.formation[0].cpu().numpy(), float(env.nominal_drone_offset[0]),
                     float(env.controller.mass), -np.array(env.cfg.sim.gravity),
                     float(env.controller.max_thrusts.sum()), env.drone_envelope_radius_m, env.group.attachment_max_force,
                     (env.group.n_nodes - 4) * env.group.node_mass + 4 * env.group.corner_mass,
                     env.group.rope_links * env.group.rope_link_mass, env.control_dt, adjustments, minimum_clearance, offset)

    if phase not in ('turn', 's'):
        stationary_tail(env, phase)
        return [], [preflight(env.route_tables[cases[0]['route']].cpu().numpy())] if minimum_clearance else []
    mark = round(SETTLED_S / env.control_dt)
    times = np.arange(env.max_episode_length + 1) * env.control_dt
    initial = env.route_tables[4, mark, 0].cpu().numpy()
    for attribute in ('route_tables', 'route_formations', 'route_gains', 'alignment', 'route_end', 'route_mid'):
        value = getattr(env, attribute)
        setattr(env, attribute, torch.cat((value, value[4:5].clone())))
    checks = []
    route_adjustments = {}
    formation = env.formation[0].cpu().numpy()
    for route, direction in [(4, 1), (5, -1)]:
        table, end, windows = bend(initial, phase, level, direction, times[mark:], transition,
                                   entry_hold, plateau, speed_margin, ramp_time)
        if end + .25 > times[-1]:
            raise ValueError('Reference and recovery do not fit in the episode horizon')
        adjustments = None
        if tilt:
            offsets = np.clip(-tilt * (table[:, 2, :2] @ formation[:, :2].T), -.12, .12)
            velocity = np.gradient(offsets, env.control_dt, axis=0)
            curvature = np.gradient(velocity, env.control_dt, axis=0)
            adjustments = np.stack((offsets, velocity, curvature), axis=1)
        if not minimum_clearance:
            checks.append(preflight(table, adjustments))
        elif adjustments is not None:
            route_adjustments[route] = np.pad(adjustments, ((mark, 0), (0, 0), (0, 0)))
        env.route_tables[route, mark:] = env.formation.new_tensor(table)
        if adjustments is not None:
            env.route_formations[route, mark:, ..., 2] += env.formation.new_tensor(adjustments)
        env.route_end[route] = end + .25
        env.route_mid[route] = (end + SETTLED_S) / 2
    if minimum_clearance:
        if tether_reference:
            controller.set_tether_reference(tether_reference)
        for route in (4, 5):
            offset = controller.tether_reference[route].cpu().numpy() if tether_reference else None
            checks.append(preflight(env.route_tables[route].cpu().numpy(), route_adjustments.get(route), offset))
    for case in cases:
        case['route'] = 4 if case['mirror'] > 0 else 5
        case['reference_peak'], case['reference_normal'] = LEVELS[level]
    return windows, checks


class RouteProgress:
    def __init__(self, env, mark):
        points = env.route_tables[4:6, mark:, 0, :2].cpu().numpy()
        arc = np.r_[0., np.linalg.norm(np.diff(points[0], axis=0), axis=1).cumsum()]
        distances = np.r_[np.arange(.20, arc[-1], .20), arc[-1]]
        indices = np.unique(np.searchsorted(arc, distances).clip(0, len(arc) - 1))
        self.waypoints = env.formation.new_tensor(points[:, indices])[env.route - 4]
        self.distance = env.formation.new_tensor(np.r_[0., arc[indices]])
        self.next = torch.zeros_like(env.route)

    def update(self, env, supported):
        goal = self.waypoints[torch.arange(len(self.next), device=self.next.device), self.next.clamp_max(self.waypoints.shape[1] - 1)]
        delta = torch.stack((env.net_center[:, :2] - goal, env.cube_position[:, :2] - goal))
        near = delta.norm(dim=-1).amax(0) <= .45
        increment = near & (self.next < self.waypoints.shape[1])
        self.next.copy_(torch.where(supported, self.next + increment, 0))

    def distance_covered(self, slot):
        return float(self.distance[self.next[slot]])


@torch.no_grad()
def evaluate(env, cases, controller, phase, windows=(), recording=None, trace_scene=None, trace=None):
    env.eval()
    state = start(env, cases)
    print('RESET', env.net_center[0].tolist(), env.cube_position[0].tolist(), flush=True)
    ended = torch.zeros_like(env.released)
    settled = ended.clone()
    lost = ended.clone()
    initial_interruptions = env.segment.interruptions.clone()
    hover_error = torch.zeros_like(env.first_contact)
    peak_net, peak_load, cruise, sat_time, fallback_time, residual, tracking, tracked, loose, force_error, corner_limit = (
        torch.zeros_like(hover_error) for _ in range(11))
    estimate_error = torch.zeros_like(hover_error)
    mark = round(SETTLED_S / env.control_dt)
    last = {'empty': 1550, 'pickup': 1350}.get(phase, env.max_episode_length)
    tail = round(2. / env.control_dt)
    cruise_first = mark + round(3.8 / env.control_dt)
    cruise_last = int((SETTLED_S + (10.8 - float(env.route_tables[4, mark, 0, 0])) / 4.6) / env.control_dt) if phase == 'straight' else 0
    target = env.formation.new_tensor([case['mass'] for case in cases])
    records = []
    previous_vel = env.cube_velocity.clone()
    filtered_acc = torch.zeros_like(previous_vel)
    previous_net = env.net_velocity.clone()
    filtered_net_acc = torch.zeros_like(previous_net)
    bend_speed = env.formation.new_zeros((len(cases), len(windows)))
    bend_acc = torch.zeros_like(bend_speed)
    checkpoints = torch.zeros_like(bend_speed, dtype=torch.bool)
    max_acc = torch.zeros_like(peak_load)
    max_net_acc = torch.zeros_like(peak_load)
    side_margin = torch.full_like(peak_load, torch.inf)
    ceiling_margin = torch.full_like(peak_load, torch.inf)
    payload_radius = env.formation.new_tensor([case['dimensions'] for case in cases]).norm(dim=-1) / 2
    payload_radius = torch.where(env.spheres[:, 0], env.half_cube[:, 0, 0], payload_radius)
    window_samples = [0] * len(windows)
    path = RouteProgress(env, mark) if windows else None
    trace_slot = next((index for index, case in enumerate(cases) if case['scene'] == trace_scene), None)
    if recording:
        recording(0, None, False)
    for tick in range(1, last + 1):
        state['agents', 'action'] = env.action_spec.zero()
        state = env._step(state)
        valid = ~ended
        position = env.route_tables[env.route, tick, 0]
        speed = env.cube_velocity.norm(dim=-1)
        measured_acc = (env.cube_velocity - previous_vel) / env.control_dt
        previous_vel.copy_(env.cube_velocity)
        filtered_acc.lerp_(measured_acc, .15)
        filtered_net_acc.lerp_((env.net_velocity - previous_net) / env.control_dt, .15)
        previous_net.copy_(env.net_velocity)
        if tick > mark:
            max_acc = torch.maximum(max_acc, filtered_acc.norm(dim=-1) * valid)
            max_net_acc = torch.maximum(max_net_acc, filtered_net_acc.norm(dim=-1) * valid)
        peak_net = torch.maximum(peak_net, env.net_velocity.norm(dim=-1) * valid)
        peak_load = torch.maximum(peak_load, speed * valid)
        envelope = torch.maximum(env.current_min.amin(1).abs(), env.current_max.amax(1).abs())
        lateral_extent = torch.maximum(envelope[:, :2], env.cube_position[:, :2].abs() + payload_radius[:, None])
        vertical_extent = torch.maximum(env.current_max[..., 2].amax(1), env.cube_position[:, 2] + payload_radius)
        side_margin.copy_(torch.where(valid, torch.minimum(side_margin, (env.field_half - lateral_extent).amin(1)), side_margin))
        ceiling_margin.copy_(torch.where(valid, torch.minimum(ceiling_margin, env.cfg.task.ceiling_m - vertical_extent), ceiling_margin))
        if tick == mark:
            settled = (env.segment.steps * env.dt >= .5) & valid
            initial_interruptions.copy_(env.segment.interruptions)
        if tick > mark:
            lost |= settled & (env.segment.interruptions > initial_interruptions)
            if path:
                path.update(env, valid & settled & ~lost & env.segment.active)
            load_reference = position.clone()
            load_reference[:, 2] += LOAD_HEIGHT_OFFSET
            scored = valid & env.released
            tracking += (env.cube_position - load_reference).square().sum(-1) * scored
            tracked += scored
            if controller.method == 'allocated':
                loose += (~controller.taut).any(-1) * valid * env.control_dt
                force_error += controller.maximum_error * valid
        if cruise_first <= tick <= cruise_last:
            cruise += speed * valid
        for index, (first, end) in enumerate(windows):
            now = tick * env.control_dt
            if first <= now < end:
                horizontal = env.cube_velocity[..., :2]
                tangent = horizontal / horizontal.norm(dim=-1, keepdim=True).clamp_min(.1)
                normal = filtered_acc[..., :2] - (filtered_acc[..., :2] * tangent).sum(-1, keepdim=True) * tangent
                bend_speed[:, index] += speed * valid
                bend_acc[:, index] += normal.norm(dim=-1) * valid
                window_samples[index] += 1
            if tick == round(.5 * (first + end) / env.control_dt):
                checkpoints[:, index] = valid & ((env.cube_position[:, :2] - position[:, :2]).norm(dim=-1) <= .45)
        if tick > last - tail:
            hover_error += (env.net_center - position).square().sum(-1) * valid
        sat_time += controller.flight.saturated.any(-1) * valid * env.control_dt
        corner_limit += env.group.last_coupling_saturated.any(-1) * valid * env.control_dt
        fallback_time += controller.fallback * valid * env.control_dt
        residual = torch.maximum(residual, controller.residual * valid)
        if tick == mark:
            estimate_error.copy_((controller.observed_mass - target).abs())
        terminal = state['done'][:, 0] & valid
        if trace_slot is not None and not bool(ended[trace_slot]) and (tick % 4 == 0 or bool(terminal[trace_slot])):
            slot = trace_slot
            vectors = torch.cat((position[slot], env.net_center[slot], env.cube_position[slot], env.cube_velocity[slot],
                                 controller.flight.force_bias[slot, :, 2], controller.corner_force[slot],
                                 controller.corner_estimate[slot], env.group.relative_tip[slot].norm(dim=-1),
                                 env.group.last_coupling_magnitude[slot])).tolist()
            trace.append((tick * env.control_dt, *vectors))
        if tick == last:
            terminal |= valid
        if terminal.any():
            for row in rows(state, terminal):
                slot = row['slot']
                hover = float((hover_error[slot] / tail).sqrt())
                actual_cruise = float(cruise[slot]) / max(1, cruise_last - cruise_first + 1)
                attitude_ok = not bool(controller.unsafe_attitude[slot])
                complete = bool(row['stage_success'] and settled[slot] and not lost[slot] and attitude_ok)
                if phase == 'empty':
                    passed = tick == last and not row['unstable'] and not row['contact'] and hover <= .1 and attitude_ok
                elif phase == 'pickup':
                    passed = tick == last and not row['unstable'] and attitude_ok and bool(settled[slot] and not lost[slot])
                elif windows:
                    means_speed = bend_speed[slot] / bend_speed.new_tensor(window_samples).clamp_min(1)
                    means_acc = bend_acc[slot] / bend_acc.new_tensor(window_samples).clamp_min(1)
                    passed = complete and bool((means_speed >= .9 * cases[slot]['reference_peak']).all()
                                               and (means_acc >= .9 * cases[slot]['reference_normal']).all()
                                               and checkpoints[slot].all() and path.next[slot] == path.waypoints.shape[1])
                else:
                    passed = complete and actual_cruise >= .9 * 4.6
                records.append(dict(**cases[slot], **row, method=controller.method, settled=int(settled[slot]),
                                    lost=int(lost[slot]), complete=int(complete), transport_pass=int(passed),
                                    net_peak_m_s=float(peak_net[slot]), payload_peak_m_s=float(peak_load[slot]),
                                    cruise_m_s=actual_cruise, hover_rms_m=hover,
                                    payload_rmse_m=float((tracking[slot] / tracked[slot].clamp_min(1)).sqrt()),
                                    measured_steps=int(tracked[slot]), saturation_s=float(sat_time[slot]),
                                    load_reference_offset_m=LOAD_HEIGHT_OFFSET,
                                    fallback_s=float(fallback_time[slot]), max_force_residual_n=float(residual[slot]),
                                    corner_saturation_s=float(corner_limit[slot]),
                                    fail_attitude=int(not attitude_ok),
                                    min_side_margin_m=float(side_margin[slot]), min_ceiling_margin_m=float(ceiling_margin[slot]),
                                    vehicle_peak_rate_rad_s=float(controller.maximum_rate[slot]),
                                    vehicle_peak_tilt_rad=float(controller.minimum_vertical_axis[slot].clamp(-1., 1.).acos()),
                                    slack_s=float(loose[slot]), mean_peak_tension_error_n=float(force_error[slot] / tracked[slot].clamp_min(1)),
                                    final_allocation_rank=int(controller.rank[slot]),
                                    final_allocation_condition=float(controller.condition[slot]),
                                    mass_error_kg=float(estimate_error[slot]), mesh_peak_m=float(env.max_virtual[slot]),
                                    first_loss_s=float(env.loss_time[slot]), depth_stop_s=float(env.stop_time[slot]),
                                    payload_peak_acc_m_s2=float(max_acc[slot]), net_peak_acc_m_s2=float(max_net_acc[slot]),
                                    bend_speed_m_s=(bend_speed[slot] / bend_speed.new_tensor(window_samples).clamp_min(1)).tolist(),
                                    bend_normal_m_s2=(bend_acc[slot] / bend_acc.new_tensor(window_samples).clamp_min(1)).tolist(),
                                    bend_window_complete=[tick * env.control_dt + 1e-9 >= end for _, end in windows],
                                    path_progress_m=path.distance_covered(slot) if path else row['transport_m'],
                                    waypoints=checkpoints[slot].tolist()))
            ended |= terminal
        if recording:
            recording(tick, records[0] if records else None, bool(terminal[0]))
        elif ended.all():
            break
        if tick % 400 == 0:
            print('STEP', tick, 'terminal', len(records), 'net', env.net_center[0].tolist(), flush=True)
    if len(records) != len(cases):
        raise RuntimeError('Missing assigned episodes')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    args = parser.parse_args()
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
        from summarize_net_indi_transport import load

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
    args.output.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(args.output).free < 30 * 1024**3:
        raise RuntimeError('Insufficient space for this run')
    cases = assignments(args.phase, args.count, args.base)
    for case in cases:
        case['gain'] = args.unload_gain
        case['brake'] = args.brake
    if args.record_scene is not None:
        cases = [case for case in cases if case['scene'] == args.record_scene]
        if len(cases) != 1:
            parser.error('Recording scene must be within the assigned batch')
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
                                                            reason=str(error), started=began.isoformat()))
            raise
        if args.record_scene is not None:
            from record_net_indi_transport import record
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
