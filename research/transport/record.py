"""Record a complete transport episode using the live Isaac camera."""

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from research.common.recording import verify
from research.common.results import outcome
from research.common.runtime import write
from research.transport.evaluation import evaluate
from omni_drones.planning.net_routes import OPEN_FIELD_M


def record(env, cases, controller, phase, windows, path):
    import omni.usd
    from omni.isaac.core.utils.viewports import set_camera_view
    from pxr import UsdGeom

    case, = cases
    stage = omni.usd.get_context().get_stage()
    UsdGeom.Imageable(stage.GetPrimAtPath(f'{env.envs_prim_paths[0]}/Room/Ceiling')).MakeInvisible()
    clock = env.sim.current_time
    horizon = {'empty': 1550, 'pickup': 1350}.get(phase, env.max_episode_length)
    open_arena = tuple(env.cfg.task.field_size) == OPEN_FIELD_M
    if open_arena:
        reference = env.route_tables[case['route'], :horizon + 1:16, 0].clone() + env.envs_positions[0]
        reference[:, 2] = .022
        field_label = f"OPEN {env.cfg.task.field_size[0]:.0f} x {env.cfg.task.field_size[1]:.0f} m"
    font = ImageFont.truetype('DejaVuSans.ttf', 24)
    ticks = []
    with imageio.get_writer(path, fps=31.25, codec='libx264', macro_block_size=None, quality=None,
                            output_params=['-crf', '15', '-preset', 'fast', '-threads', '4']) as writer:
        def frame(tick, terminal, first_terminal):
            if env.depth_stop[0]:
                raise RuntimeError('Depth hard stop during recording')
            if tick % 4 and not first_terminal and tick != horizon:
                return
            nodes = env.group.net_nodes_view.get_world_poses(clone=False)[0][0]
            net = nodes.mean(0).cpu().numpy()
            payload = env.cube.get_world_poses(clone=False)[0][0].cpu().numpy()
            focus = net + [.4, 0., .85]
            if phase != 'empty':
                focus += .36 * (payload - net)
            eye = focus + ([4.5, -10.5, 4.2] if open_arena else [2.8, -7.8, 1.5])
            eye[2] = min(eye[2], float(env.cfg.task.ceiling_m) - .25)
            set_camera_view(eye=eye.tolist(), target=focus.tolist(), camera_prim_path='/OmniverseKit_Persp')
            env.debug_draw.clear()
            if open_arena:
                env.debug_draw.segments(reference[:-1], reference[1:], color=(.14, .31, .63, 1.), size=3.)
            edges = env.net_edges
            env.debug_draw.segments(nodes[edges[:, 0]], nodes[edges[:, 1]], color=(.25, .67, .78, 1.), size=2.5)
            ropes = env.group.rope_segs_view.get_world_poses(clone=False)[0][0]
            drones = env.drone.get_state()[0, :, :3] + env.envs_positions[0]
            strands = torch.cat((nodes[env.group.corner_indices, None], ropes.flip(1), drones[:, None]), dim=1)
            env.debug_draw.segments(strands[:, :-1], strands[:, 1:], color=(.96, .69, .36, 1.), size=2.)
            if tick == 0:
                np.testing.assert_allclose(net[:2], env.camera_xy, atol=.0002, rtol=0.)
                np.testing.assert_allclose(payload, case['target'], atol=.0002, rtol=0.)
                for _ in range(6):
                    env.sim.render()
                assert env.sim.current_time == clock
            env.sim.render()
            rgb = env.render('rgb_array').copy()
            assert rgb.shape == (1080, 1920, 3) and np.ptp(rgb) > 0
            image = Image.fromarray(rgb)
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((22, 933, 1000, 1060), radius=6, fill=(15, 22, 31))
            draw.text((38, 950), f"{controller.method.upper()} | {phase} | {case['scene']} | {case['shape']} | {case['mass']*1000:.0f} g | {env.dt*1000:.0f} ms", font=font)
            draw.text((38, 985), f'{tick * env.control_dt:.3f} s | Payload speed {float(env.cube_velocity[0].norm()):.2f} m/s', font=font)
            if open_arena:
                draw.text((505, 985), field_label + ' | Blue: planned path', font=font)
            status = 'Supported' if env.segment.active[0] else 'Awaiting support'
            if terminal:
                status = f"Score at {terminal['episode_len'] * env.control_dt:.3f} s | {outcome(terminal)}"
            draw.text((38, 1020), status, font=font)
            writer.append_data(np.asarray(image))
            ticks.append(tick)

        result, = evaluate(env, cases, controller, phase, windows, recording=frame)
    elapsed = env.sim.current_time - clock
    assert abs(elapsed - horizon * env.control_dt) < 1e-4
    score = int(result['episode_len'])
    metadata = dict(outcome=outcome(result), end_s=elapsed, score_s=score * env.control_dt, frame_ticks=ticks,
                    source='Isaac Sim 4.1 live RTX / PhysX', episode=result, physics_ms=env.dt * 1000,
                    field_m=list(env.cfg.task.field_size), ceiling_m=float(env.cfg.task.ceiling_m),
                    decoded=verify(path, ticks, score, horizon))
    write(path.with_suffix('.json'), metadata)
    print('VERIFIED', path.name, metadata['outcome'], flush=True)
    return [result]
