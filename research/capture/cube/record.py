"""Capture a live Isaac Sim camera through the full scoring horizon."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import traceback

import imageio.v2 as imageio
import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFont
import torch

from research.capture.cube.audit import episodes
from research.capture.cube.study import check_parameters, digest, evaluate, make_policy, read, validate_episode_budget, write
from omni_drones import init_simulation_app


def verify(path):
    metadata = read(path.with_suffix('.isaac.json'))
    ticks = metadata['rendered_steps']
    assert not metadata['interrupted'] and ticks[0] == 0 and ticks[-1] == metadata['record_end_step']
    assert metadata['score_terminal_step'] in ticks
    assert all(0 < following - previous <= 4 for previous, following in zip(ticks, ticks[1:]))
    assert metadata['sha256'] == digest(path)
    probe = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
        '-show_entries', 'stream=width,height,nb_read_frames,duration', '-of', 'json', str(path)])
    stream, = json.loads(probe)['streams']
    assert [stream['width'], stream['height']] == [1920, 1080]
    assert int(stream['nb_read_frames']) == len(ticks)
    assert abs(float(stream['duration']) - metadata['actual_physics_s']) <= 3 * .032
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(path), '-f', 'null', '-'], check=True)
    return metadata


def record(root, folder, slot, target):
    original = episodes(folder)[slot]
    output = target.parent / target.stem
    protocol = read(root / 'protocol.json')
    validate_episode_budget(protocol, root)
    output.mkdir(parents=True, exist_ok=False)
    cfg = OmegaConf.load(folder / 'config.yaml')
    cfg.env.num_envs = cfg.task.env.num_envs = 1
    cfg.record_video = True
    cfg.viewer.resolution = [1920, 1080]
    OmegaConf.save(cfg, output / 'config.yaml', resolve=True)
    weight = read(folder / 'weights.json').get(original['method'])
    if weight and (root / 'frozen.json').exists() and folder.name.startswith('holdout-'):
        assert digest(Path(weight)) == read(root / 'frozen.json')['weights'][original['method']]['sha256']
    routes = read(folder / 'routes.json')
    app = init_simulation_app(cfg)
    partial = target.with_suffix('.partial.mp4')
    timestamps = []
    meta = dict(source=str(folder), original=original, resolution=[1920, 1080], physics_dt=cfg.sim.dt,
                weight_sha256=digest(Path(weight)) if weight else None, capture='live Isaac Sim RTX camera and PhysX rerun')
    try:
        from omni_drones.envs.isaac_env import IsaacEnv
        import omni.usd
        from pxr import UsdGeom
        from omni.isaac.core.utils.viewports import set_camera_view

        env = IsaacEnv.REGISTRY['NetCaptureCube'](cfg, headless=True)
        env.enable_render(False)
        env.set_seed(cfg.seed)
        env.set_routes([OmegaConf.merge(cfg.task, route) for route in routes])
        check_parameters(env, cfg, root)
        stage = omni.usd.get_context().get_stage()
        UsdGeom.Imageable(stage.GetPrimAtPath(f'{env.envs_prim_paths[0]}/Room/Ceiling')).MakeInvisible()
        actors = []
        if weight:
            policy = make_policy(cfg, env, protocol)
            policy.actor.load_state_dict(torch.load(weight, map_location='cpu')['policy']['actor'])
            actors.append((policy.actor.eval(), env.route.new_tensor([0])))
        case = {key: original[key] for key in ('scene', 'group', 'route', 'offset', 'target', 'method')}
        font = ImageFont.truetype('DejaVuSans.ttf', 23)
        clock = env.sim.current_time
        with imageio.get_writer(partial, fps=1 / (4 * env.control_dt), codec='libx264', macro_block_size=None,
                                quality=None, output_params=['-crf', '15', '-preset', 'fast', '-threads', '4']) as writer:
            def frame(tick, terminal, first_terminal):
                if tick % 4 and not first_terminal and tick != env.max_episode_length:
                    return
                nodes = env.group.net_nodes_view.get_world_poses(clone=False)[0][0]
                net = nodes.mean(0).cpu().numpy()
                cube = env.cube.get_world_poses(clone=False)[0][0].cpu().numpy()
                if not np.isfinite(np.r_[net, cube]).all():
                    raise RuntimeError(f'Non-finite captured scene at tick {tick}')
                delta = cube - net
                focus = net + np.array([.4, 0., .55]) + .30 * delta.clip(-6., 6.)
                distance = max(1., np.linalg.norm(delta) / 4.5)
                eye = focus + distance * np.array([2.8, -6.3, 1.45])
                eye[2] = min(eye[2], float(cfg.task.ceiling_m) - .25)
                set_camera_view(eye=eye.tolist(), target=focus.tolist(), camera_prim_path='/OmniverseKit_Persp')
                env.debug_draw.clear()
                edges = env.net_edges
                env.debug_draw.segments(nodes[edges[:, 0]], nodes[edges[:, 1]], color=(.25, .67, .78, 1.), size=2.5)
                env.sim.render()
                if tick == 0:
                    env.sim.render()
                rgb = env.render('rgb_array').copy()
                if rgb.shape != (1080, 1920, 3) or np.ptp(rgb) == 0:
                    raise RuntimeError(f'Invalid camera output at tick {tick}')
                image = Image.fromarray(rgb)
                draw = ImageDraw.Draw(image)
                if terminal:
                    conditions = [field[5:] for field in env._extra_stats if field.startswith('fail_') and terminal[field]]
                    verdict = 'success' if terminal['stage_success'] else ('timeout' if terminal['timeout'] else ', '.join(conditions))
                    phase = f'Score at {terminal["episode_len"] * env.control_dt:.3f} s: {verdict}'
                    if tick > terminal['episode_len']:
                        phase += ' | continuing physics'
                else:
                    phase = 'Supporting cube' if env.segment.active[0] else ('Cube released' if env.released[0] else 'Hover support active')
                draw.rounded_rectangle((22, 923, 1180, 1060), radius=6, fill=(15, 22, 31))
                draw.text((42, 942), f'Isaac Sim | scene {case["scene"]} | {case["method"]}', font=font, fill='white')
                draw.text((42, 980), f'{tick * env.control_dt:05.3f} s | {env.dt * 1000:g} ms', font=font, fill='white')
                draw.text((42, 1018), phase, font=font, fill='white')
                writer.append_data(np.asarray(image))
                timestamps.append(tick)

            result, = evaluate(env, [case], output, actors, recording=frame)
        terminal_step = int(result['episode_len'])
        elapsed = env.sim.current_time - clock
        assert abs(elapsed - env.max_episode_length * env.control_dt) < 1e-4
        partial.rename(target)
        keys = ('stage_success', 'high_speed_complete', 'timeout', *(key for key in original if key.startswith('fail_')))
        write(target.with_suffix('.isaac.json'), dict(**meta, interrupted=False, episode=result, rendered_steps=timestamps,
             score_terminal_step=terminal_step, record_end_step=env.max_episode_length, actual_physics_s=elapsed,
             score_differences={key: [original[key], result[key]] for key in keys if original[key] != result[key]}, sha256=digest(target)))
        verify(target)
        print('VIDEO VERIFIED', target, terminal_step, env.max_episode_length, flush=True)
    except BaseException:
        (output / 'error.txt').write_text(traceback.format_exc())
        traceback.print_exc()
        if partial.exists():
            write(partial.with_suffix('.isaac.json'), dict(**meta, interrupted=True, rendered_steps=timestamps))
        raise
    finally:
        app.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('folder', type=Path, nargs='?')
    parser.add_argument('slot', type=int, nargs='?')
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('--representative', action='store_true')
    args = parser.parse_args()
    if args.representative:
        if any(value is not None for value in (args.folder, args.slot, args.output)):
            parser.error('Specify a batch and slot or use --representative')
        source = args.root / 'video-selection.json'
        for entry in read(source):
            subprocess.run([sys.executable, '-m', 'research.capture.cube.record', str(args.root), entry['folder'], str(entry['slot']),
                            str(args.root / 'video' / entry['filename'])], check=True)
        raise SystemExit(0)
    if args.folder is None or args.slot is None or args.output is None or args.output.suffix != '.mp4' or args.output.exists():
        parser.error('Choose a new .mp4 path')
    record(args.root, args.folder, args.slot, args.output)
