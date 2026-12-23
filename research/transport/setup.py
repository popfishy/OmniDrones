"""Prepare payload geometry, pickup references and braking for transport."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from omni_drones.controllers.net_observer import Observer
from omni_drones.controllers.net_unload import unload
from omni_drones.planning.net_routes import matrix_routes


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
