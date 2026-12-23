"""Score live transport episodes for both batch runs and camera recordings."""

import numpy as np
import torch

from research.common.runtime import rows, start
from omni_drones.planning.net_routes import START as SETTLED_S


LOAD_HEIGHT_OFFSET = -.27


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
