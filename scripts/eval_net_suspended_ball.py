"""Run the suspended-sphere controls or a seeded flight evaluation."""

import argparse
import csv
import json
from pathlib import Path
import traceback

import numpy as np
import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

from eval_net_gate import evaluation_config, scenarios
from omni_drones import init_simulation_app


VIDEO_RESOLUTION = (1920, 1080)
VIDEO_STRIDE = 2
VIDEO_PLAYBACK_SPEED = 0.8


def sample(env):
    t = int(env.progress_buf[0])
    row = {'step': t, 'time_s': t * env.dt, 'tension_n': float(env.suspension_n[0]),
           'applied_tension_n': float(env.applied_tension_n[0]), 'broken': int(env.broken[0]),
           'contact_step': int(env.first_contact_step[0]), 'break_step': int(env.break_step[0]),
           'last_contact_before_break_step': int(env.last_contact_before_break_step[0]),
           'support_step': int(env.support_step[0]), 'recovery_step': int(env.recovery_step[0]),
           'contained': int(env.contained[0]), 'relative_speed_m_s': float(env.relative_speed[0]),
           'penetration_m': float(env.penetration_m[0]), 'net_pitch_deg': float(env.net_pitch[0]),
           'net_roll_deg': float(env.net_roll[0]), 'net_sag_m': float(env.net_sag[0]),
           'net_tilt_deg': float(env.net_tilt[0]), 'fitted_tilt_deg': float(env.fitted_tilt[0]),
           'local_contact_tilt_deg': float(env.local_contact_tilt[0]),
           'attachment_m': float(env.attachment_error[0]), 'spacing_m': float(env.spacing[0]),
           'ceiling_clearance_m': float(env.ceiling_clearance[0]),
           'peak_motor_fraction': float(env.drone.throttle[0].max())}
    if hasattr(env, 'rotor_visuals'):
        for i, speeds in enumerate(env.rotor_visuals.previous_speed.tolist(), 1):
            row.update({f'drone_{i}_rotor_{j}_rad_s': speed for j, speed in enumerate(speeds, 1)})
    for prefix, value in (('p', env.net_center), ('v', env.net_velocity), ('ref_p', env.reference_position),
                          ('ref_v', env.reference_velocity), ('ref_a', env.reference_acceleration),
                          ('ball_p', env.ball_position), ('ball_v', env.ball_velocity),
                          ('relative_p', env.relative_position), ('contact_f', env.contact_force),
                          ('relative_v', env.ball_velocity - env.net_velocity)):
        row.update({f'{prefix}_{axis}': x for axis, x in zip('xyz', value[0].tolist())})
    row.update({f'drone_{i}_z': float(z) for i, z in enumerate(env.drone_z[0], 1)})
    nodes, _, _, _ = env._link_poses()
    row.update({f'node_{i}_{axis}': value for i, node in enumerate(nodes[0].tolist())
                for axis, value in zip('xyz', node)})
    pitch, roll = env.attitude_table[t, 1].rad2deg(), env.attitude_table[t, 0].rad2deg()
    row.update(ref_pitch_deg=float(pitch), ref_roll_deg=float(roll))
    row.update({f'reward_{term}': value for term, value in zip(env.reward_terms, env.reward_components[0].tolist())})
    row['residual_max_fraction'] = float(env.last_action[0].abs().max())
    return row


def event_measurements(env, i, row):
    data = {'peak_penetration_m': float(env.peak_penetration[i])}
    for key in ('first_slack_step', 'first_reload_step', 'last_support_step', 'first_limit_step',
                'first_limit_code', 'saturation_steps', 'peak_throttle'):
        data[key] = float(getattr(env, key)[i])
    stages = ('', 'ceiling', 'spacing', 'attachment', 'nonfinite', 'ball_floor')
    reason = stages[int(data['first_limit_code'])]
    if env.generalization and not env.reference_valid[i]:
        reason = 'reference_infeasible'
    if not reason and not row['complete_success']:
        if not row['contact_step']:
            reason = 'no_contact'
        elif not row['break_step']:
            reason = 'no_break'
        elif not row['break_due_to_contact']:
            reason = 'unattributed_break'
        elif not row['support_step'] or row['transport_m'] < env.assessment.transport_distance_m:
            reason = 'insufficient_support_or_transport'
        elif not row['recovery_step']:
            reason = 'recovery'
        else:
            reason = 'approach_or_terminal'
    data['first_failure'] = reason
    for label, measured, step in (
        ('contact', env.contact_snapshot[i], row['contact_step']),
        ('break', env.break_snapshot[i], row['break_step']),
    ):
        keys = ('vx_m_s', 'vy_m_s', 'vz_m_s', 'speed_m_s', 'horizontal_m_s', 'climb_deg',
                'pitch_deg', 'roll_deg', 'tilt_deg', 'fitted_tilt_deg', 'local_tilt_deg', 'tension_n', 'drone_height_range_m')
        values = [None]*len(keys)
        if step:
            vx, vy, vz, pitch, roll, tilt, fitted, local, tension, height_range = measured.tolist()
            horizontal = np.hypot(vx, vy)
            values = [vx, vy, vz, np.hypot(horizontal, vz), horizontal, np.rad2deg(np.arctan2(vz, horizontal)),
                      pitch, roll, tilt, fitted, local, tension, height_range]
        data.update({f'{label}_{key}': value for key, value in zip(keys, values)})
    return data


def write_rows(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def overlay(env, trace):
    from omni.isaac.core.utils.viewports import set_camera_view
    from PIL import Image, ImageDraw, ImageFont

    center = (env.net_center[0] + env.envs_positions[0]).cpu().numpy()
    target = center + np.array([0.9, 0., 1.05])
    # Keep the tracking camera inside the room below the ceiling slab.
    eye = target + np.array([2.8, -7.8, 1.5])
    eye[2] = min(eye[2], env.ceiling - 0.25)
    set_camera_view(eye=eye.tolist(), target=target.tolist())
    nodes, _, ropes, _ = env._link_poses()
    origin = env.envs_positions[0]
    drones = (env.current_min[0, :4] + env.current_max[0, :4]) / 2
    edges = env.net_edges
    env.debug_draw.clear()
    env.debug_draw.segments(nodes[0, edges[:, 0]] + origin, nodes[0, edges[:, 1]] + origin,
                            color=(0.25, 0.67, 0.78, 1.), size=2.5)
    strands = torch.cat((nodes[0, env.group.corner_indices, None], ropes[0].flip(1), drones[:, None]), dim=1) + origin
    env.debug_draw.segments(strands[:, :-1], strands[:, 1:], color=(0.96, 0.69, 0.36, 1.), size=2.)
    # The drone and ball meshes already show these bodies. DebugDraw.plot
    # connects consecutive positions as a polyline, so it cannot mark them.
    anchor = env.anchor[0]
    ceiling_marker = anchor.new_tensor([[-0.35, 0., 0.], [0., -0.35, 0.]])
    env.debug_draw.segments(anchor + ceiling_marker, anchor - ceiling_marker,
                            color=(0.75, 0.78, 0.83, 1.), size=2.)
    if not env.broken[0]:
        env.debug_draw.segments(env.anchor[:1], env.ball_position[:1] + env.envs_positions[:1], color=(0.9, 0.8, 0.20, 1.0), size=2.0)
    env.rotor_visuals.render()
    env.sim.render()
    if len(trace) == 1:
        env.sim.render()
    image = Image.fromarray(env.render('rgb_array').copy())
    if image.size != VIDEO_RESOLUTION:
        raise RuntimeError(f'Unexpected native capture resolution: {image.size}')
    draw = ImageDraw.Draw(image)
    margin = 22
    x, y = margin, image.height - 103 - margin
    font = ImageFont.truetype('DejaVuSans.ttf', 12)
    draw.rounded_rectangle((x, y, x + 195, y + 103), radius=6, fill=(15, 22, 31))
    row = trace[-1]
    phase = ('Recovery confirmed' if row['recovery_step'] else 'Carrying ball' if row['support_step']
             else 'Rope detached' if row['broken'] else 'Net–ball contact' if row['contact_step'] else 'Suspended')
    draw.text((x + 12, y + 8), f"{row['time_s']:.2f} s  |  {phase}", fill='white', font=font)
    table = env.reference_batch[0] if env.generalization else env.reference_table
    reference = table[:env.reference_final_step+1:5, 0].cpu().numpy()
    low, high = reference[:, 0].min(), reference[:, 0].max()

    def project(px, pz):
        return x + 8 + (px - low) / (high - low) * 179, y + 58 - (pz - 2.56) * 16

    draw.line([project(px, pz) for px, _, pz in reference], fill=(104, 225, 206), width=2)
    measured = [project(r['p_x'], r['p_z']) for r in trace[:-1:4]]
    measured.append(project(row['p_x'], row['p_z']))
    draw.line(measured, fill=(255, 172, 98), width=3)
    draw.text((x + 8, y + 69), f"Rope {row['applied_tension_n']:.2f} N · Net {row['contact_f_z']:.2f} N", fill='white', font=font)
    speed = np.linalg.norm([row[f'v_{axis}'] for axis in 'xyz'])
    draw.text((x + 8, y + 85), f"Speed {speed:.2f} m/s · Vz {row['v_z']:+.2f}", fill='white', font=font)
    return np.asarray(image)


@torch.inference_mode()
def run(cfg, args):
    from omni.isaac.version import get_version
    from omni_drones.envs.transport.net_suspended_ball import NetSuspendedBall

    torch.manual_seed(args.seed)
    env = NetSuspendedBall(cfg, headless=True).eval()
    env.set_seed(args.seed)
    checkpoint = None
    if args.checkpoint:
        from omni_drones.learning.ppo.mappo import MAPPO

        checkpoint = MAPPO(cfg.algo, env.observation_spec, env.action_spec, env.reward_spec, env.device)
        checkpoint.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
        checkpoint.actor.eval().requires_grad_(False)
    if args.scenarios:
        seeds = [(row['seed'], [row[key] for key in ('ball_height_m', 'start_x_m', 'start_y_m', 'start_z_offset_m')])
                 for row in json.loads(args.scenarios.read_text())]
        env.fixed_scenarios = env.formation.new_tensor([values for _, values in seeds])
    else:
        seeds = list(scenarios('holdout', args.batch, args.seed))
        env.fixed_starts = env.formation.new_tensor([(cfg.task.start_x + x * cfg.task.start_x_jitter,
                                                      y * cfg.task.start_y_jitter) for _, (x, y) in seeds])
    env.enable_render(False)
    for _ in range(3):
        state = env.reset()
        torch.testing.assert_close(env.ball_position, env.ball_initial - env.envs_positions, rtol=0, atol=2e-4)
        tension = env.applied_tension_n[env.reference_valid] if env.generalization else env.applied_tension_n
        torch.testing.assert_close(tension, torch.full_like(tension, env.ball_cfg.mass_kg * env.gravity), rtol=0, atol=2e-4)
        assert env.finite.all() and not env.broken.any() and not env.first_contact_step.any()
    if args.check_reward_reset:
        from tensordict import TensorDict

        if env.num_envs < 2:
            raise ValueError('Partial reset requires at least two environments')
        reset_tensors = (env.reward_totals, env.reward_components, env.rewarded_support,
                         env.rewarded_transport, env.first_contact_step, env.recovery_step, env.hold_steps)
        for value in reset_tensors:
            value[:2] = 1
        if env.generalization:
            old_ball = env.ball_initial.clone()
            old_rope = env.rest_length.clone()
            old_reference = env.reference_batch.clone()
            old_scenarios = env.scenario.clone()
            original_case = env.fixed_scenarios[0].clone()
            env.fixed_scenarios[0] = env.scenario_bounds.mean(-1)
            env.fixed_scenarios[0, 1:] += env.formation.new_tensor([.03, .04, .05])
        mask = torch.arange(env.num_envs, device=env.device) == 0
        env.reset(TensorDict({'_reset': mask}, env.batch_size, device=env.device))
        if env.generalization:
            for actual, old in ((env.ball_initial, old_ball), (env.rest_length, old_rope), (env.reference_batch, old_reference)):
                assert not torch.equal(actual[0], old[0]) and torch.equal(actual[1:], old[1:])
            torch.testing.assert_close(env.scenario[0], env.fixed_scenarios[0])
            torch.testing.assert_close(env.scenario[1:], old_scenarios[1:])
            env.fixed_scenarios[0] = original_case
        for value in reset_tensors:
            if value[0].any() or not (value[1] == 1).all():
                raise RuntimeError('Partial reset failed to isolate suspended-ball reward state')
        state = env.reset()
    expected_observation = env.observation_spec['agents', 'observation'].shape
    assert state['agents', 'observation'].shape == expected_observation
    trace = [sample(env)] if args.batch == 1 else []
    final = [None] * env.num_envs
    closest_distance = env.relative_position.norm(dim=-1)
    closest_velocity = env.net_velocity.clone()
    closest_step = torch.zeros_like(env.progress_buf, dtype=torch.long)
    rendered_steps = [0]
    if args.video:
        import imageio.v2 as imageio
        import omni.usd
        from pxr import UsdGeom
        from net_forest_rotor_visuals import RotorVisuals

        stage = omni.usd.get_context().get_stage()
        ceiling_path = f'{env.envs_prim_paths[0]}/Room/Ceiling'
        # Hide only the render geometry. The ceiling collider remains in the scene.
        UsdGeom.Imageable(stage.GetPrimAtPath(ceiling_path)).MakeInvisible()
        env.rotor_visuals = RotorVisuals(env.drone)
        trace[0] = sample(env)
        env.sim.render()
        video_fps = args.playback_speed / (VIDEO_STRIDE * env.dt)
        writer = imageio.get_writer(
            args.output / 'episode.mp4', fps=video_fps, codec='libx264', macro_block_size=None,
            quality=None, output_params=['-crf', '15', '-preset', 'fast', '-movflags', '+faststart'],
        )
    else:
        writer = None
    limits = min(round(3 / env.dt), env.max_episode_length) if args.static else env.max_episode_length
    try:
        if writer:
            frame = overlay(env, trace)
            for _ in range(round(2 * video_fps)):
                writer.append_data(frame)
        with set_exploration_type(ExplorationType.MODE):
            for step in range(1, limits + 1):
                if args.static:
                    # Static control uses the equilibrium ball and a hovering assembly at its start.
                    env._apply_control()
                    env.sim.step(render=False)
                    env.progress_buf += 1
                    state = env._compute_state_and_obs()
                    state.update(env._compute_reward_and_done())
                else:
                    if checkpoint is None:
                        state['agents', 'action'] = env.action_spec.zero()
                    else:
                        checkpoint.actor(state)
                    state = env.step(state)['next']
                if writer:
                    env.rotor_visuals.advance(env.dt)
                if args.batch == 1:
                    trace.append(sample(env))
                done = state['done'][:, 0]
                observed = state['stats']
                distance = env.relative_position.norm(dim=-1)
                closer = distance < closest_distance
                closest_distance = torch.where(closer, distance, closest_distance)
                closest_velocity = torch.where(closer[:, None], env.net_velocity, closest_velocity)
                closest_step = torch.where(closer, step, closest_step)
                for i in (done | (step == limits)).nonzero().flatten().tolist():
                    if final[i] is None:
                        final[i] = dict(seed=seeds[i][0], start_x_m=float(env.start_xy[i, 0]),
                                        start_y_m=float(env.start_xy[i, 1]),
                                        **{key: float(value[i, 0]) for key, value in observed.items()})
                        if env.generalization:
                            final[i].update(ball_height_m=seeds[i][1][0], start_z_offset_m=seeds[i][1][3],
                                            reference_generated=int(env.reference_valid[i]),
                                            reference_failure=env.reference_failures[int(env.reference_failure_code[i])])
                        final[i].update(event_measurements(env, i, final[i]))
                        final[i].update(closest_center_distance_m=float(closest_distance[i]),
                                        closest_center_time_s=int(closest_step[i]) * env.dt,
                                        closest_center_speed_m_s=float(closest_velocity[i].norm()),
                                        closest_center_vz_m_s=float(closest_velocity[i, 2]))
                finished = all(result is not None for result in final)
                if writer and (step % VIDEO_STRIDE == 0 or finished):
                    frame = overlay(env, trace)
                    writer.append_data(frame)
                    rendered_steps.append(step)
                if finished:
                    break
        if writer:
            for _ in range(round(4 * video_fps)):
                writer.append_data(frame)
    finally:
        if writer:
            writer.close()
    write_rows(args.output / 'episodes.csv', final)
    if trace:
        write_rows(args.output / 'trace.csv', trace)
    t = np.arange(env.reference_final_step + 1) * env.dt
    fields = ['time_s'] + [f'{quantity}_{axis}' for quantity in ('p', 'v', 'a') for axis in 'xyz']
    fields += ['roll_deg', 'pitch_deg', 'yaw_deg']
    fields += [f'drone_{i}_{quantity}_{axis}' for quantity in ('p', 'v', 'a') for i in range(1, 5) for axis in 'xyz']
    table = env.reference_batch[0] if env.generalization else env.reference_table
    pva = table[:len(t)].cpu().numpy()
    drones = pva[:, :, None, :] + env.reference.formation(t, env.formation[0].cpu().numpy())
    drones[:, 0, :, 2] += float(env.nominal_drone_offset[0])
    np.savetxt(args.output / 'reference.csv', np.column_stack((t, pva.reshape(-1, 9),
               np.rad2deg(env.reference.attitude(t)), drones.transpose(0, 2, 1, 3).reshape(-1, 36))),
               delimiter=',', header=','.join(fields), comments='')
    diagnostics = env.reference.diagnostics()
    if env.generalization:
        diagnostics['reference_csv_scenario_seed'] = seeds[0][0]
        diagnostics['note'] = 'Polynomial coefficients describe the base path. The CSV includes the first environment offsets.'
    (args.output / 'trajectory.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    summary = dict(isaac_sim=get_version()[0], dt_s=env.dt, episodes=len(final),
                   contact=sum(r['contact_step'] > 0 for r in final), break_after_contact=sum(r['break_due_to_contact'] > 0 for r in final),
                   broken=sum(r['break_step'] > 0 for r in final), supported=sum(r['support_step'] > 0 for r in final),
                   recovered=sum(r['recovery_step'] > 0 for r in final), complete=sum(r['complete_success'] > 0 for r in final),
                   speed_pass=sum(r['speed_pass'] > 0 for r in final),
                   high_speed_complete=sum(r['high_speed_complete'] > 0 for r in final),
                   nominal_ceiling_clearance_m=env.nominal_ceiling_clearance,
                   nominal_minimum_spacing_m=env.nominal_spacing,
                   attribution_window_steps=env.attribution_steps)
    if args.check_reward_reset:
        summary['partial_reward_reset_verified'] = True
    if args.video:
        summary['video'] = dict(resolution=list(cfg.viewer.resolution), fps=video_fps,
                                stride_steps=VIDEO_STRIDE, playback_speed=args.playback_speed,
                                rendered_steps=rendered_steps, initial_hold_frames=round(2*video_fps),
                                final_hold_frames=round(4*video_fps), terminal_step=int(final[0]['episode_len']))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(summary, flush=True)


def main():
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--seed', type=int, default=97120)
    parser.add_argument('--scenarios', type=Path, help='JSON list of fixed generalization cases')
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--playback-speed', type=float, choices=(.8, 1.), default=VIDEO_PLAYBACK_SPEED)
    parser.add_argument('--static', action='store_true')
    parser.add_argument('--check-reward-reset', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--airframe', choices=('hummingbird', 'differential'), default='hummingbird')
    parser.add_argument('--override', action='append', default=[])
    args = parser.parse_args()
    if args.scenarios:
        if args.airframe != 'differential':
            parser.error('--scenarios requires --airframe differential')
        cases = json.loads(args.scenarios.read_text())
        if not cases:
            parser.error('--scenarios must contain at least one case')
        keys = ('ball_height_m', 'start_x_m', 'start_y_m', 'start_z_offset_m')
        if any(not isinstance(row, dict) or not isinstance(row.get('seed'), int)
               or not all(isinstance(row.get(key), (int, float)) and np.isfinite(row[key]) for key in keys)
               for row in cases):
            parser.error('Every scenario requires a seed and four finite initial conditions')
        args.batch = len(cases)
        args.override.append('generalization.enabled=true')
    elif any(override == 'generalization.enabled=true' for override in args.override):
        parser.error('Generalization evaluation requires a fixed --scenarios manifest')
    if args.video and args.batch != 1:
        parser.error('--video requires --batch 1')
    args.output.mkdir(parents=True, exist_ok=True)
    task = 'NetSuspendedBallDifferential' if args.airframe == 'differential' else 'NetSuspendedBall'
    cfg = evaluation_config(args.batch, args.video, task, task_overrides=[f'task.{x}' for x in args.override])
    if args.video:
        cfg.viewer.resolution = list(VIDEO_RESOLUTION)
    (args.output / 'config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))
    app = init_simulation_app(cfg)
    try:
        run(cfg, args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    main()
