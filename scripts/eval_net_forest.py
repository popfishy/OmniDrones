"""Create reproducible map suites and evaluate four-drone net transport."""

import argparse
import atexit
import csv
import hashlib
import json
import math
from pathlib import Path
import time
import traceback
from types import ModuleType
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from torchrl.envs.utils import ExplorationType, set_exploration_type

from eval_net_gate import ROOT, evaluation_config, scenarios
from omni_drones import init_simulation_app

# The same planner also runs before Isaac starts, including for rejected layouts.
transport = ModuleType('forest_planning_transport')
transport.__path__ = [str(ROOT / 'omni_drones/envs/transport')]
sys.modules[transport.__name__] = transport
from forest_planning_transport.forest_course import DIFFICULTIES, ForestTrajectory, describe_layout, generate_map, geometric_corridor, plan_route


FAILURES = ('', 'collision', 'boundary', 'clearance', 'spacing', 'attachment', 'minimum_forward', 'mean_forward')


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def save_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def make_suite(task, size, seed):
    suite, rejected = [], []
    for value in range(seed, seed + 50 * size):
        layout = generate_map(task, value)
        openings, reason = geometric_corridor(task, layout)
        if openings is None:
            rejected.append({'layout': layout, 'reason': reason})
        else:
            suite.append(layout)
        if len(suite) == size:
            return {'maps': suite, 'rejected': rejected, 'first_candidate_seed': seed,
                    'attempted': len(suite) + len(rejected), 'rejection_rate': len(rejected)/(len(suite)+len(rejected))}
    raise RuntimeError(f'Only {len(suite)} geometrically feasible maps after {50*size} attempts')


def reference_data(folder, env, i):
    route = env.routes[i]
    times = np.arange(int(env.final_steps[i])+1)*env.dt
    pva = env.reference_table[i, :len(times)].cpu().numpy() if env.cfg.task.get('random_forest', {}).get('altitude_ramp_s') else route.sample(times)
    offsets = route.offsets(times, env.formation[i].cpu().numpy())
    drones = pva[:, :, None] + offsets
    drones[:, 0, :, 2] += float(env.nominal_offset[i])
    fields = ['time_s', 'lateral_scale'] + [f'net_{q}_{a}' for q in 'pva' for a in 'xyz']
    fields += [f'drone_{i}_{q}_{a}' for q in 'pva' for i in range(1,5) for a in 'xyz']
    np.savetxt(folder/'reference.csv', np.column_stack((times, route.width(times), pva.reshape(-1,9),
              drones.transpose(0, 2, 1, 3).reshape(-1,36))),
               delimiter=',', header=','.join(fields), comments='', fmt='%.7f')


def sample(env, i):
    row = dict(step=int(env.progress_buf[i]), time_s=float(env.progress_buf[i])*env.dt,
               clearance_m=float(env.step_clearance[i]), width_m=float(env.width[i]),
               spacing_m=float(env.spacing[i]), attachment_m=float(env.attachment_error[i]),
               first_failure_code=int(env.first_code[i]), entered=int(env.entry_step[i]>0), exited=int(env.exit_step[i]>0))
    for prefix, field in [('pos', env.net_center), ('ref_pos', env.reference_position),
                          ('ref_vel', env.reference_velocity), ('vel', env.filtered_velocity), ('cargo', env.cargo_pos)]:
        row.update({f'{prefix}_{axis}': value for axis, value in zip('xyz', field[i].tolist())})
    return row


def get_frame(env, trace):
    from omni.isaac.core.utils.viewports import set_camera_view
    from PIL import Image, ImageDraw

    center = (env.net_center[0] + env.envs_positions[0]).cpu().numpy()
    target = center + [1.25, 0., .30]
    set_camera_view(eye=(target + [-2.4, -4.5, 8.5]).tolist(), target=target.tolist())
    env.group.update_visual_grid(env.debug_draw)
    env.debug_draw.plot(env.cargo_pos[:1] + env.envs_positions[:1], size=8., color=(1., .67, .1, 1.))
    env.sim.render()
    if len(trace) == 1:
        env.sim.render()
    image = Image.fromarray(env.render('rgb_array').copy())
    draw = ImageDraw.Draw(image)
    x, y = 12, image.height - 131
    draw.rectangle((x, y, x+224, y+119), fill=(15, 22, 31))
    r = trace[-1]
    stage = 'Exited' if r['exited'] else 'Inside' if r['entered'] else 'Approach'
    if r['first_failure_code']:
        stage = FAILURES[r['first_failure_code']].replace('_', ' ')
    draw.text((x+7,y+5), f"{r['time_s']:.2f} s | {stage}", fill='white')
    route = env.routes[0]
    route_points = route.path.sample(np.linspace(0, route.path.length, 240))[0]
    x0, x1 = route.path.start_x, route.path.finish_x
    half = env.cfg.task.field_size[1] / 2

    def point(a, b):
        return x+8+(a-x0)/(x1-x0)*208, y+52-b/half*29

    for ox, oy, radius, _ in env.layouts[0]['cylinders']:
        px, py = point(ox,oy)
        size = 208*radius/(x1-x0)
        draw.ellipse((px-size, py-size, px+size, py+size), fill=(116, 111, 92))
    draw.line([point(a,b) for a,b,_ in route_points], fill=(104,225,206), width=1)
    draw.line([point(row['pos_x'],row['pos_y']) for row in trace[::4]], fill=(255,172,98), width=2)
    draw.text((x+7,y+83), 'Reference', fill=(104,225,206))
    draw.text((x+75,y+83), 'Measured', fill=(255,172,98))
    draw.text((x+7,y+99), f"Vx {r['vel_x']:.2f} m/s | clearance {r['clearance_m']:.2f} m", fill='white')
    return np.asarray(image)


@torch.inference_mode()
def simulate(cfg, plans, args, *, collect=sample, environment=None, render_frame=get_frame,
             video_stride=4, setup_video=None, success_tail_s=0., advance_video=None, playback_speed=.8,
             viewport_frame=None, app_running=None):
    from omni.isaac.version import get_version
    from omni_drones.envs.transport.net_forest import NetForestLoaded

    environment = NetForestLoaded if environment is None else environment
    env = environment(cfg, headless=cfg.headless, layouts=[m for m,_ in plans], routes=[r for _,r in plans]).eval()
    env.set_seed(4500)
    perturb = [next(scenarios('holdout', 1, m['seed'] + 401000))[1] for m,_ in plans]
    env.fixed_starts = env.formation.new_tensor([(cfg.task.start_x + x*cfg.task.start_x_jitter,
                                                  y*cfg.task.start_y_jitter) for x,y in perturb])
    policy = None
    if args.checkpoint:
        from omni_drones.learning.ppo.mappo import MAPPO

        policy = MAPPO(cfg.algo, env.observation_spec, env.action_spec, env.reward_spec, env.device)
        policy.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
        policy.actor.eval().requires_grad_(False)
    env.enable_render(False)
    for _ in range(3):
        state = env.reset()
        # The reset frame uses instantaneous bounds because it follows a teleport.
        initialized = (env.finite & ~env._out_of_bounds()
                       & (env.attachment_error <= cfg.task.assessment.maximum_startup_attachment_m)
                       & (env.step_clearance > 0))
        if initialized.all():
            break
    else:
        invalid_maps = [plans[i][0]['seed'] for i in (~initialized).nonzero().flatten().tolist()]
        details = [(plans[i][0]['seed'], round(float(env.attachment_error[i]), 4), bool(env._out_of_bounds()[i]))
                   for i in (~initialized).nonzero().flatten().tolist()]
        raise RuntimeError(f'Non-finite initial PhysX state before maneuver rollout on {invalid_maps}; reset diagnostics {details}')
    assert state['agents', 'observation'].shape == env.observation_spec['agents', 'observation'].shape
    torch.testing.assert_close(env.net_center[:, :2], env.fixed_starts, rtol=0., atol=.004)
    rows = [None] * env.num_envs
    writer = None
    if (args.video or viewport_frame) and setup_video:
        setup_video(env)
    if args.video:
        import imageio.v2 as imageio

        video_fps = playback_speed / (video_stride*env.dt)
        writer = imageio.get_writer(args.output/'episode.mp4', fps=video_fps, codec='libx264',
                                    macro_block_size=None, quality=None,
                                    output_params=['-crf', '15', '-preset', 'fast', '-movflags', '+faststart'])
    traces = [[collect(env,i)] for i in range(env.num_envs)] if args.video or args.trace else None
    post_finish = []
    try:
        if viewport_frame:
            viewport_frame(env)
            playback_start = time.monotonic()
        if writer:
            frame = render_frame(env, traces[0])
            for _ in range(round(2*video_fps)):
                writer.append_data(frame)
        rendered_steps = [0]
        with set_exploration_type(ExplorationType.MODE):
            for step in range(1, env.max_episode_length+1):
                if app_running is not None and not app_running():
                    raise SystemExit('Isaac Sim window was closed before the run finished')
                if policy is None:
                    state['agents','action'] = env.action_spec.zero()
                else:
                    policy.actor(state)
                state = env.step(state)['next']
                if (writer or viewport_frame) and advance_video:
                    advance_video(env)
                stats = state['stats']
                if traces is not None:
                    for i in range(len(rows)):
                        if rows[i] is None:
                            traces[i].append(collect(env,i))
                for i in state['done'][:,0].nonzero().flatten().tolist():
                    if rows[i] is not None:
                        continue
                    result = {name: float(value[i,0]) for name,value in stats.items()}
                    code = int(result['first_failure_code'])
                    failure = FAILURES[code] if code else ('timeout' if result['timeout'] else 'unstable' if result['unstable'] else '')
                    component = int(result['first_component'])
                    name = ('drone' if component < 4 else 'tether' if component < 4+4*env.group.rope_links else
                            'net' if component < env.component_count-1 else 'cargo') if component >= 0 else ''
                    rows[i] = dict(map_seed=plans[i][0]['seed'], start_x_m=float(env.fixed_starts[i,0]),
                                   start_y_m=float(env.fixed_starts[i,1]), status='flown', first_failure=failure,
                                   first_component_type=name, first_failure_s=(int(result['first_failure_step']) or step)*env.dt if failure else 0.,
                                   **result)
                finished = all(r is not None for r in rows)
                if viewport_frame and (step % video_stride == 0 or finished):
                    viewport_frame(env)
                    delay = playback_start + step * env.dt - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                if writer and (step % video_stride == 0 or finished):
                    if finished:
                        traces[0][-1]['video_status'] = ('Course complete' if rows[0]['complete_success']
                                                        else 'Contact - run ended' if rows[0]['contact']
                                                        else 'Run ended')
                    frame = render_frame(env, traces[0])
                    writer.append_data(frame)
                    rendered_steps.append(step)
                if finished:
                    break
            if writer and rows[0] is not None and rows[0]['complete_success'] and success_tail_s > 0.:
                finish_step = int(rows[0]['episode_len'])
                tail_steps = round(success_tail_s / env.dt / video_stride) * video_stride
                for step in range(finish_step+1, finish_step+tail_steps+1):
                    state['agents','action'] = env.action_spec.zero()
                    state = env.step(state)['next']
                    if advance_video:
                        advance_video(env)
                    stats = state['stats']
                    if not bool(stats['complete_success'][0,0]):
                        raise RuntimeError(f'Post-finish observation lost stable completion at step {step}')
                    row = collect(env, 0)
                    row['video_status'] = 'Post-finish hover'
                    post_finish.append(row)
                    if (step-finish_step) % video_stride == 0:
                        frame = render_frame(env, [*traces[0], *post_finish])
                        writer.append_data(frame)
                        rendered_steps.append(step)
        if writer:
            for _ in range(round(4*video_fps)):
                writer.append_data(frame)
            save_json(args.output/'video.json', dict(fps=video_fps, resolution=list(cfg.viewer.resolution),
                      first_step=0, last_step=rendered_steps[-1], terminal_step=int(rows[0]['episode_len']),
                      playback_speed=playback_speed,
                      post_finish_steps=len(post_finish), simulation_dt_s=env.dt,
                      rendered_steps=rendered_steps, first_hold_frames=round(2*video_fps),
                      last_hold_frames=round(4*video_fps)))
    finally:
        if writer:
            writer.close()
    if any(r is None for r in rows):
        raise RuntimeError('A simulated map has no terminal record')
    if post_finish:
        for row in post_finish:
            row.pop('video_status')
        save_csv(args.output/'post_finish_trace.csv', post_finish)
    if traces:
        for i, (layout,route) in enumerate(plans):
            folder = args.output/str(layout['seed'])
            folder.mkdir(exist_ok=True)
            traces[i][-1].pop('video_status', None)
            save_csv(folder/'trace.csv', traces[i])
            reference_data(folder,env,i)
    return rows, get_version()[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--difficulty', choices=DIFFICULTIES, required=True)
    parser.add_argument('--speed', choices=('conservative','fast'), default='conservative')
    parser.add_argument('--seed', type=int, default=260701)
    parser.add_argument('--maps', type=int, default=1)
    parser.add_argument('--map-file', type=Path)
    parser.add_argument('--map-seed', type=int, help='select a single map from the frozen suite')
    parser.add_argument('--generate-only', action='store_true')
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--override', action='append', default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    overrides = [f'task.forest.difficulty={args.difficulty}',f'task.forest.speed={args.speed}',
                 *(f'task.{o}' for o in args.override)]
    cfg = evaluation_config(1,args.video,'NetForestLoaded',task_overrides=[*overrides,'viewer.resolution=[960,544]'])
    suite = json.loads(args.map_file.read_text()) if args.map_file else make_suite(cfg.task,args.maps,args.seed)
    if args.map_seed is not None:
        suite = {'maps':[m for m in suite['maps'] if m['seed']==args.map_seed], 'rejected':[]}
    if not suite['maps'] or (args.video and len(suite['maps'])!=1):
        parser.error('Provide at least one map and select exactly one for video')
    save_json(args.output/'maps.json',suite)
    records, plans, diagnostics = [], [], []
    for layout in suite['maps']:
        openings, reason = geometric_corridor(cfg.task,layout)
        record = dict(map_seed=layout['seed'], **describe_layout(cfg.task,layout))
        if openings is not None:
            path, reason = plan_route(cfg.task,layout,openings)
        if reason:
            record.update(status='infeasible_map' if openings is None else 'planning_failure', first_failure=reason, complete_success=0)
            records.append(record)
        else:
            route = ForestTrajectory(path,cfg.task)
            plans.append((layout,route))
            y = path.controls[:,1]
            record.update(status='planned', turns=int(np.count_nonzero(np.diff(y)[:-1]*np.diff(y)[1:]<0)),
                          **route.diagnostics())
        diagnostics.append(record)
    save_json(args.output/'planning.json',diagnostics)
    if args.generate_only:
        print(f'{len(plans)} planned out of {len(suite["maps"])} frozen maps, {len(suite.get("rejected",[]))} rejected before freeze')
        return
    version = None
    app = None
    if plans:
        cfg.task.env.num_envs = len(plans)
        (args.output/'config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
        app = init_simulation_app(cfg)
        atexit.register(app.close)
        try:
            flown, version = simulate(cfg,plans,args)
            records.extend(flown)
        except Exception:
            traceback.print_exc()
            raise
    records.sort(key=lambda row:row['map_seed'])
    save_csv(args.output/'episodes.csv',records)
    passed = [r for r in records if r['complete_success']]
    data = dict(isaac_sim=version, map_count=len(records), complete=len(passed), flown=len(plans),
                planning_failures=sum(r['status']=='planning_failure' for r in records),
                geometric_rejections=len(suite.get('rejected',[])),
                checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
                mean_successful_transit_s=float(np.mean([r['transit_seconds'] for r in passed])) if passed else None,
                mean_successful_forward_m_s=float(np.mean([r['mean_forward_m_s'] for r in passed])) if passed else None)
    save_json(args.output/'summary.json',data)
    print(data,flush=True)
    if app is not None:
        atexit.unregister(app.close)
        app.close()


if __name__ == '__main__':
    main()
