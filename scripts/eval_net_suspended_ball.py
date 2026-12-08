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
           'attachment_m': float(env.attachment_error[0]), 'spacing_m': float(env.spacing[0]),
           'ceiling_clearance_m': float(env.ceiling_clearance[0])}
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
    return row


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
    env.sim.render()
    if len(trace) == 1:
        env.sim.render()
    image = Image.fromarray(env.render('rgb_array').copy())
    draw = ImageDraw.Draw(image)
    margin = 22
    x, y = margin, image.height - 158 - margin
    font = ImageFont.truetype('DejaVuSans.ttf', 17)
    draw.rounded_rectangle((x, y, x + 390, y + 158), radius=8, fill=(15, 22, 31))
    row = trace[-1]
    phase = ('Recovery confirmed' if row['recovery_step'] else 'Carrying ball' if row['support_step']
             else 'Rope detached' if row['broken'] else 'Net–ball contact' if row['contact_step'] else 'Suspended')
    draw.text((x + 12, y + 8), f"{row['time_s']:.2f} s  |  {phase}", fill='white', font=font)
    reference = env.reference.sample(np.linspace(0, env.reference.times[-1], 180))[:, 0]
    low, high = reference[:, 0].min(), reference[:, 0].max()

    def project(px, pz):
        return x + 12 + (px - low) / (high - low) * 366, y + 90 - (pz - 2.56) * 35

    draw.line([project(px, pz) for px, _, pz in reference], fill=(104, 225, 206), width=2)
    measured = [project(r['p_x'], r['p_z']) for r in trace[:-1:4]]
    measured.append(project(row['p_x'], row['p_z']))
    draw.line(measured, fill=(255, 172, 98), width=3)
    draw.text((x + 12, y + 103), f"Rope {row['applied_tension_n']:.3f} N  |  Support {row['contact_f_z']:.3f} N", fill='white', font=font)
    draw.text((x + 12, y + 127), f"Vz {row['v_z']:+.2f} m/s  |  Pitch {row['net_pitch_deg']:+.1f}°  |  Roll {row['net_roll_deg']:+.1f}°", fill='white', font=font)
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
    seeds = list(scenarios('holdout', args.batch, args.seed))
    env.fixed_starts = env.formation.new_tensor([(cfg.task.start_x + x * cfg.task.start_x_jitter,
                                                  y * cfg.task.start_y_jitter) for _, (x, y) in seeds])
    env.enable_render(False)
    for _ in range(3):
        state = env.reset()
        torch.testing.assert_close(env.ball_position, env.ball_initial - env.envs_positions, rtol=0, atol=2e-4)
        torch.testing.assert_close(env.applied_tension_n, torch.full_like(env.applied_tension_n, .04 * 9.81), rtol=0, atol=2e-4)
        assert env.finite.all() and not env.broken.any() and not env.first_contact_step.any()
    expected_observation = env.observation_spec['agents', 'observation'].shape
    assert state['agents', 'observation'].shape == expected_observation
    trace = [sample(env)] if args.batch == 1 else []
    final = [None] * env.num_envs
    if args.video:
        import imageio.v2 as imageio
        import omni.usd
        from pxr import UsdGeom

        stage = omni.usd.get_context().get_stage()
        ceiling_path = f'{env.envs_prim_paths[0]}/Room/Ceiling'
        # Hide only the render geometry. The ceiling collider remains in the scene.
        UsdGeom.Imageable(stage.GetPrimAtPath(ceiling_path)).MakeInvisible()
        env.sim.render()
        video_fps = VIDEO_PLAYBACK_SPEED / (VIDEO_STRIDE * env.dt)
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
                if args.batch == 1:
                    trace.append(sample(env))
                done = state['done'][:, 0]
                observed = state['stats']
                for i in (done | (step == limits)).nonzero().flatten().tolist():
                    if final[i] is None:
                        final[i] = dict(seed=seeds[i][0], start_x_m=float(env.fixed_starts[i, 0]),
                                        start_y_m=float(env.fixed_starts[i, 1]),
                                        **{key: float(value[i, 0]) for key, value in observed.items()})
                finished = all(result is not None for result in final)
                if writer and (step % VIDEO_STRIDE == 0 or finished):
                    frame = overlay(env, trace)
                    writer.append_data(frame)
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
    pva = env.reference.sample(t)
    drones = pva[:, :, None, :] + env.reference.formation(t, env.formation[0].cpu().numpy())
    drones[:, 0, :, 2] += float(env.nominal_drone_offset[0])
    np.savetxt(args.output / 'reference.csv', np.column_stack((t, pva.reshape(-1, 9),
               np.rad2deg(env.reference.attitude(t)), drones.reshape(-1, 36))),
               delimiter=',', header=','.join(fields), comments='')
    (args.output / 'trajectory.json').write_text(json.dumps(env.reference.diagnostics(), indent=2) + '\n')
    summary = dict(isaac_sim=get_version()[0], dt_s=env.dt, episodes=len(final),
                   contact=sum(r['contact_step'] > 0 for r in final), break_after_contact=sum(r['break_due_to_contact'] > 0 for r in final),
                   broken=sum(r['break_step'] > 0 for r in final), supported=sum(r['support_step'] > 0 for r in final),
                   recovered=sum(r['recovery_step'] > 0 for r in final), complete=sum(r['complete_success'] > 0 for r in final),
                   nominal_ceiling_clearance_m=env.nominal_ceiling_clearance)
    if args.video:
        summary['video'] = dict(resolution=list(cfg.viewer.resolution), fps=video_fps,
                                stride_steps=VIDEO_STRIDE, playback_speed=VIDEO_PLAYBACK_SPEED)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(summary, flush=True)


def main():
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--seed', type=int, default=97120)
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--static', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--override', action='append', default=[])
    args = parser.parse_args()
    if args.video and args.batch != 1:
        parser.error('--video requires --batch 1')
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = evaluation_config(args.batch, args.video, 'NetSuspendedBall', task_overrides=[f'task.{x}' for x in args.override])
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
