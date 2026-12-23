"""Continuous 1x Isaac Sim camera reruns of selected domain test cases."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import traceback

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from run_net_domains import OUT, ROUTES, SEED, config, initialize, init_simulation_app, evaluate, load, write, batch


def verify(path, ticks, score_step, horizon=1850):
    assert ticks[0] == 0 and score_step in ticks and ticks[-1] == horizon
    assert all(0 < after - before <= 4 for before, after in zip(ticks, ticks[1:]))
    probe = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
        '-show_entries', 'stream=width,height,nb_read_frames,duration', '-of', 'json', str(path)])
    stream, = json.loads(probe)['streams']
    assert int(stream['nb_read_frames']) == len(ticks) and abs(float(stream['duration']) - horizon * .008) < .096
    assert [stream['width'], stream['height']] == [1920, 1080]
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(path), '-f', 'null', '-'], check=True)
    return stream


def outcome(record):
    if 'transport_pass' in record:
        if int(record['transport_pass']):
            return 'transport complete'
        if not int(record['settled']) and float(record['stage_success']):
            return 'late pickup'
        if int(record['lost']):
            return 'support interrupted'
        return ', '.join(key[5:] for key in record if key.startswith('fail_') and float(record[key])) or 'timeout'
    if float(record['depth_stop_s']):
        return 'depth stop'
    if int(record['passed']):
        return 'complete'
    if float(record['stage_success']):
        return 'complete but below speed'
    return ', '.join(key[5:] for key in record if key.startswith('fail_') and float(record[key])) or 'timeout'


def record(scene, ms, stability=None, transfer=None, unload=False, adaptive=None, variant=3):
    if adaptive:
        from stage5_stability import SLIP, initialize as initialize_stability
        from run_net_preshape import prepare
        from train_net_adaptive import cases_for
        source = adaptive
        parameters = json.loads(source.with_suffix('.json').read_text())
        assert parameters['phase'] == 'dev' and parameters['ms'] == ms
        assert parameters['comparison'] == ['plain', 'slip', 'control', 'recurrent']
        cases = cases_for('dev', 0)
        controller = dict(SLIP, smooth='z') if variant >= 2 and parameters.get('smooth_z') else SLIP
        variants = [({}, controller if variant else {})]
        weight = Path(parameters['weight'])
        folder = source.parent.parent / 'video'
        label = 'MAPPO ' + parameters['comparison'][variant]
    elif transfer:
        from run_net_transfer import assignments, configure, evaluate as evaluate_transfer
        source = transfer
        parameters = json.loads(source.with_suffix('.json').read_text())
        assert parameters['phase'] in ('matrix', 'validation') and parameters['ms'] == ms
        method = parameters['method']
        assert method in ('lee', 'paired', 'adaptive')
        cases = assignments(parameters['phase'], parameters['count'] // (2 if method == 'paired' else 1), parameters['base'])
        if method == 'adaptive':
            unload = True
        folder = source.parent.parent / 'video'
        label = 'Transport ' + (method if method != 'paired' else 'unload' if unload else 'Lee')
    elif stability:
        from stage5_stability import RESULTS, ORIGINAL, assignments, candidates, initialize as initialize_stability
        variants = candidates(stability)
        source = RESULTS / f'{stability}-original-2700000-{ms}ms.csv'
        cases = assignments(2700000, 60, True, variants)
        weight = ORIGINAL
        folder = RESULTS / 'video'
        label = f'MAPPO {stability}'
    else:
        source = OUT / f'test-best-{ms}ms.csv'
        cases = batch('test')
        weight = OUT / 'best.pt'
        folder = OUT / 'video'
        label = 'MAPPO best'
    folder.mkdir(exist_ok=True)
    with source.open() as stream:
        original, = [row for row in csv.DictReader(stream) if int(row['scene']) == scene
                     and (not adaptive or int(row['variant']) == variant)
                     and ('unload' not in row or row['unload'] == str(unload))]
    case, = [case for case in cases if case['scene'] == scene]
    prefix = f'{stability}-' if stability else ''
    if transfer:
        prefix = source.stem + ('-unload-' if unload else '-')
    if adaptive:
        prefix = f'{source.stem}-{variant}-'
    path = folder / f"{prefix}{case['shape']}-{scene}-{ms}ms.mp4"
    assert not path.exists() and shutil.disk_usage(folder).free > 30 * 1024**3
    cfg = config(ms, 1, SEED, video=True, retain_entry_normal=True)
    if transfer:
        cfg.task.env.max_episode_length = 3100
    cfg.task.sim.enable_scene_query_support = False
    app = init_simulation_app(cfg)
    try:
        import omni.usd
        from pxr import UsdGeom
        from omni.isaac.core.utils.viewports import set_camera_view

        route = ROUTES[2 if transfer else case['route']]
        camera = route.get('start_x', cfg.task.start_x)
        env = initialize_stability(cfg, [case], variants, camera) if stability or adaptive else initialize(cfg, [case], camera)
        stage = omni.usd.get_context().get_stage()
        UsdGeom.Imageable(stage.GetPrimAtPath(f'{env.envs_prim_paths[0]}/Room/Ceiling')).MakeInvisible()
        if transfer:
            if method == 'paired':
                case['unload'] = unload
            if method == 'adaptive':
                case.update(unload=True, brake=parameters['bias'], gentle=parameters.get('gentle', False),
                            gain=parameters.get('gain', 1.))
            observer = configure(env, [case], parameters['phase'], method, parameters.get('lift', 3.4))
            weight, frames = None, 0
        else:
            policy, frames = load(cfg, env, weight)
            actor = policy.actor
            if adaptive:
                prepare(env, [case], [parameters['settings'] if variant >= 2 else (0., False)])
                if variant == 3:
                    from omni_drones.learning.recurrent_residual_mappo import RecurrentResidual
                    network = RecurrentResidual(policy).to(env.device)
                    weight = Path(parameters['resume'])
                    saved = torch.load(weight, map_location=env.device)
                    assert saved['added'] == parameters['added_before'] and saved['settings'] == parameters['settings']
                    assert saved.get('smooth_z', False) == parameters.get('smooth_z', False)
                    network.load_state_dict(saved['network'])
                    frames += saved['added']
                    hidden = None

                    def actor(state):
                        nonlocal hidden
                        distribution, hidden, _ = network(state['agents', 'observation'][None], hidden)
                        state['agents', 'action'] = distribution.mean[0].tanh()
                        return state
        clock = env.sim.current_time
        font = ImageFont.truetype('DejaVuSans.ttf', 20)
        ticks = []
        metadata = dict(method=label, weight=str(weight), frames=frames, scene=case, route=route, physics_ms=ms, control_ms=8,
                        feedback=variants[0][1] if stability or adaptive else {},
                        test_outcome=outcome(original),
                        source='Isaac Sim 4.1 live RTX / PhysX')
        if transfer:
            metadata.update(route=parameters, weight=None)
        if adaptive:
            metadata.update(variant=variant, settings=parameters['settings'] if variant >= 2 else [0., False])
        with imageio.get_writer(path, fps=31.25, codec='libx264', macro_block_size=None, quality=None,
                                output_params=['-crf', '15', '-preset', 'fast', '-threads', '4']) as writer:
            def frame(tick, terminal, first_terminal):
                if tick % 4 and not first_terminal and tick != env.max_episode_length:
                    return
                if env.depth_stop[0]:
                    raise RuntimeError('Hard depth stop during recording; not a complete recording')
                nodes = env.group.net_nodes_view.get_world_poses(clone=False)[0][0]
                net = nodes.mean(0).cpu().numpy()
                payload = env.cube.get_world_poses(clone=False)[0][0].cpu().numpy()
                delta = payload - net
                focus = net + np.array([.65, 0., .85]) + .45 * delta
                eye = focus + max(1., np.linalg.norm(delta) / 5.6) * np.array([2.8, -7.8, 1.5])
                eye[2] = min(eye[2], float(cfg.task.ceiling_m) - .25)
                set_camera_view(eye=eye.tolist(), target=focus.tolist(), camera_prim_path='/OmniverseKit_Persp')
                env.debug_draw.clear()
                edges = env.net_edges
                env.debug_draw.segments(nodes[edges[:, 0]], nodes[edges[:, 1]], color=(.25, .67, .78, 1.), size=2.5)
                ropes = env.group.rope_segs_view.get_world_poses(clone=False)[0][0]
                drones = env.drone.get_state()[0, :, :3] + env.envs_positions[0]
                strands = torch.cat((nodes[env.group.corner_indices, None], ropes.flip(1), drones[:, None]), dim=1)
                env.debug_draw.segments(strands[:, :-1], strands[:, 1:], color=(.96, .69, .36, 1.), size=2.)
                if tick == 0:
                    metadata['reset'] = dict(net=net.tolist(), payload=payload.tolist(), drones=drones.tolist())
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
                if terminal:
                    phase = f"Score at {terminal['episode_len'] * env.control_dt:.3f} s: {outcome(terminal)}"
                    if tick > terminal['episode_len']:
                        phase += ' | continuing physics'
                else:
                    phase = 'Supported' if env.segment.active[0] else ('Released' if env.released[0] else 'Hover compensation active')
                draw.rounded_rectangle((22, 938, 775, 1060), radius=6, fill=(15, 22, 31))
                draw.text((38, 950), f"Isaac Sim | {scene} | {case['shape']} | {case['mass']*1000:.1f} g | {label} | {ms} ms", font=font, fill='white')
                speed = f'{float(env.contact_speed[0]):.3f} m/s' if env.released[0] else 'pending'
                draw.text((38, 985), f'{tick * env.control_dt:05.3f} s | First contact speed: {speed}', font=font, fill='white')
                draw.text((38, 1020), phase, font=font, fill='white')
                writer.append_data(np.asarray(image))
                ticks.append(tick)

            if transfer:
                result, = evaluate_transfer(env, [case], observer, parameters['phase'], method, recording=frame)
            else:
                result, = evaluate(env, [case], actor, recording=frame)
        elapsed = env.sim.current_time - clock
        assert abs(elapsed - env.max_episode_length * env.control_dt) < 1e-4
        score = int(result['episode_len'])
        stream = verify(path, ticks, score, env.max_episode_length)
        metadata.update(episode=result, actual_outcome=outcome(result), score_step=score, score_s=score * env.control_dt,
                        end_s=elapsed, end_step=ticks[-1], rendered_steps=ticks, decoded=stream)
        write(path.with_suffix('.json'), metadata)
        print('VERIFIED', path.name, outcome(result), score, len(ticks), flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=int)
    parser.add_argument('ms', type=int, choices=[1, 2])
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--stability', choices=['baseline', 'feedback'])
    options.add_argument('--transfer', type=Path)
    options.add_argument('--adaptive', type=Path)
    parser.add_argument('--variant', type=int, choices=range(4), default=3)
    parser.add_argument('--unload', action='store_true')
    args = parser.parse_args()
    record(args.scene, args.ms, args.stability, args.transfer, args.unload, args.adaptive, args.variant)
