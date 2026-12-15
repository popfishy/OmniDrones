"""Generate certified forest suites and evaluate width adaptation in Isaac Sim."""

import argparse
import atexit
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import sys
import traceback

if __name__ == '__main__' and '--gui' in sys.argv and os.environ.get('DISPLAY'):
    import ctypes

    ctypes.CDLL('libX11.so.6').XInitThreads()

import numpy as np
from omegaconf import OmegaConf

import eval_net_forest as legacy
from eval_net_gate import evaluation_config
from forest_planning_transport.random_forest_course import (
    RandomForestTrajectory, generate_map, restore_path, screen_map,
)
from omni_drones import init_simulation_app


def make_suite(task, first_seed, count):
    maps, rejected = [], []
    for seed in range(first_seed, first_seed+task.random_forest.maximum_candidate_count):
        layout = generate_map(task, seed)
        _, reason = screen_map(task, layout)
        if reason:
            rejected.append(dict(seed=seed, reason=reason, cylinders=layout['cylinders'],
                                 rejected_tree_draws=layout['rejected_tree_draws']))
        else:
            maps.append(layout)
            print('Selected', seed, layout['barriers_m'], flush=True)
            if len(maps) == count:
                break
    total = len(maps)+len(rejected)
    return dict(maps=maps, rejected=rejected, attempted=total,
                rejection_reasons=dict(Counter(row['reason'] for row in rejected)),
                first_candidate_seed=first_seed, requested=count)


def sample(env, index):
    row = legacy.sample(env, index)
    lower, upper = env.current_min[index].amin(0), env.current_max[index].amax(0)
    drones = (env.current_min[index, :4]+env.current_max[index, :4])/2
    reference_step = min(row['step'], env.width_table.shape[1]-1)
    row.update(front_x_m=float(upper[0]), rear_x_m=float(lower[0]),
               lower_y_m=float(lower[1]), upper_y_m=float(upper[1]),
               peak_motor_fraction=float(env.drone.throttle[index].max()),
               pair_0_2_m=float((drones[0]-drones[2]).norm()), pair_1_3_m=float((drones[1]-drones[3]).norm()),
               scale=float(env.width_table[index, reference_step]), net_edge_m=float(env.virtual_error[index]))
    row.update({f'raw_vel_{axis}': value for axis, value in zip('xyz', env.net_velocity[index].tolist())})
    if hasattr(env, 'rotor_visuals'):
        for i, speeds in enumerate(env.rotor_visuals.previous_speed.tolist()):
            row.update({f'drone_{i+1}_rotor_{j+1}_rad_s': speed for j, speed in enumerate(speeds)})
    return row


def setup_video(env):
    import omni.usd
    from pxr import Gf, UsdGeom
    from net_forest_rotor_visuals import RotorVisuals

    env.rotor_visuals = RotorVisuals(env.drone)

    stage = omni.usd.get_context().get_stage()
    root = env.envs_prim_paths[0]
    # Cut away the upper parts in the camera view while leaving the complete
    # cylinder in the collision scene and the swept clearance calculation.
    render_height = 2.25
    for i, (x, y, radius, _) in enumerate(env.layouts[0]['cylinders']):
        physical = stage.GetPrimAtPath(f'{root}/Forest/Trunk_{i}')
        UsdGeom.Imageable(physical).MakeInvisible()
        shown = UsdGeom.Cylinder.Define(stage, f'{root}/VideoTrunks/Trunk_{i}')
        shown.CreateRadiusAttr(radius)
        shown.CreateHeightAttr(render_height)
        shown.AddTranslateOp().Set(Gf.Vec3d(x, y, render_height/2))
        shown.CreateDisplayColorAttr([(0.36, 0.24+0.025*(i % 4), 0.13)])


def render_viewport(env):
    from omni.isaac.core.utils.viewports import set_camera_view
    import torch

    origin = env.envs_positions[0]
    center = (env.net_center[0]+origin).cpu().numpy()
    target = center+[0.35, 0., 0.63]
    set_camera_view(eye=(target+[-3.1, -3.0, 6.6]).tolist(), target=target.tolist())
    nodes, _, ropes, _ = env._link_poses()
    drones = (env.current_min[0, :4]+env.current_max[0, :4])/2
    strands = torch.cat((nodes[0, env.group.corner_indices, None], ropes[0].flip(1), drones[:, None]), dim=1)+origin
    env.debug_draw.clear()
    edges = env.net_edges
    env.debug_draw.segments(nodes[0, edges[:, 0]]+origin, nodes[0, edges[:, 1]]+origin,
                            color=(0.25, 0.77, 0.82, 1.), size=2.8)
    env.debug_draw.segments(strands[:, :-1], strands[:, 1:], color=(0.99, 0.75, 0.36, 1.), size=2.)
    env.rotor_visuals.render()
    env.sim.render()


def render_frame(env, trace):
    from PIL import Image, ImageDraw, ImageFont

    render_viewport(env)
    if len(trace) == 1:
        env.sim.render()
    image = Image.fromarray(env.render('rgb_array').copy())
    if image.size != (1920, 1080):
        raise RuntimeError(f'Unexpected native capture resolution: {image.size}')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('DejaVuSans.ttf', 13)
    x, y = 16, image.height - 113
    draw.rounded_rectangle((x, y, x+205, y+97), radius=6, fill=(15, 22, 31))
    row = trace[-1]
    draw.text((x+7, y+5), f"{row['time_s']:.2f} s   width {row['width_m']:.2f} m", fill='white', font=font)
    route = env.routes[0].path
    reference = route.sample(np.linspace(0, route.length, 230))[0]
    scale, half = 191/(route.finish_x-route.start_x), env.cfg.task.field_size[1]/2

    def project(px, py):
        return x+7+scale*(px-route.start_x), y+50-py/half*26

    for cx, cy, radius, _ in env.layouts[0]['cylinders']:
        a, b = project(cx, cy)
        r = max(1., radius*scale)
        draw.ellipse((a-r, b-r, a+r, b+r), fill=(126, 111, 93))
    draw.line([project(a, b) for a,b,_ in reference], fill=(104, 225, 206), width=1)
    measured = [project(r['pos_x'], r['pos_y']) for r in trace[:-1:8]]
    measured.append(project(row['pos_x'], row['pos_y']))
    draw.line(measured, fill=(255, 172, 98), width=2)
    status = row.get('video_status')
    if status is None:
        if row['pos_x'] < env.cfg.task.entry_x:
            zone = 'Outside / inlet'
        elif row['rear_x_m'] > env.cfg.task.exit_x:
            zone = 'Outside / outlet'
        else:
            zone = 'Inside'
        status = legacy.FAILURES[row['first_failure_code']] or zone
        status = f"{status}   {math.hypot(row['vel_x'], row['vel_y']):.2f} m/s"
    draw.text((x+7, y+79), status, fill='white', font=font)
    draw.text((image.width-169, image.height-24), 'Trunks shown in cutaway', fill='white', font=font)
    return np.asarray(image)


def formation_result(trace, task, layout):
    p = task.random_forest
    t, x, y, width, pair_a, pair_b, clearance, scale = np.array([
        [r[k] for k in ('time_s','pos_x','pos_y','width_m','pair_0_2_m','pair_1_3_m','clearance_m','scale')]
        for r in trace]).T
    expanded = (width >= p.expanded_width_min_m) & (np.minimum(pair_a, pair_b) >= p.expanded_pair_min_m)
    compact = (width <= p.compressed_width_max_m) & (np.maximum(pair_a, pair_b) <= p.compressed_pair_max_m)
    hold = max(1, math.ceil(p.shape_hold_s / (t[1]-t[0]))) if len(t) >= 2 else 1
    rows = []
    bottlenecks = []
    columns = np.array(layout['cylinders'])
    half = task.field_size[1]/2
    # Measured x can show a small regression while hovering. Use crossing
    # chronology rather than binary search on a potentially unsorted trace.
    traveled = np.maximum.accumulate(x)
    for i, section in enumerate(layout['narrow_sections']):
        enter = np.searchsorted(traveled, section['enter_x_m'])
        leave = np.searchsorted(traveled, section['leave_x_m'], side='right')
        after = np.searchsorted(traveled, section['recover_by_x_m'], side='right')
        within = slice(enter, leave)
        after = min(len(t), max(after, leave+hold))
        compact_ok = enter >= hold and leave > enter and leave < len(t) and compact[enter-hold:leave].all()
        search = np.flatnonzero(np.convolve(expanded[leave:after], np.ones(hold, dtype=int), mode='valid') == hold) if after-leave >= hold else []
        recovered = len(search) > 0
        first_recover = leave + search[0]+hold-1 if recovered else None
        before_start = np.flatnonzero((scale[:enter] < 1.-1e-4) & (x[:enter] >= section['enter_x_m']-p.minimum_transition_m-0.30))
        start = int(before_start[0]) if before_start.size else None
        row = dict(map_seed=layout['seed'], section=i, **section, compressed=int(compact_ok), recovered=int(recovered),
                   width_enter_m=float(width[enter]) if enter < len(t) else None,
                   width_min_m=float(width[within].min()) if leave > enter else None,
                   width_max_m=float(width[within].max()) if leave > enter else None,
                   pair_0_2_max_m=float(pair_a[within].max()) if leave > enter else None,
                   pair_1_3_max_m=float(pair_b[within].max()) if leave > enter else None,
                   minimum_clearance_m=float(clearance[within].min()) if leave > enter else None,
                   width_command_start_s=float(t[start]) if start is not None else None,
                   recovery_s=float(t[first_recover]-t[leave]) if recovered else None,
                   recovery_m=float(x[first_recover]-x[leave]) if recovered else None)
        rows.append(row)
        for j in section['barrier_indices']:
            left, right = layout['barriers_m'][j]
            first, last = np.searchsorted(traveled, [left, right])
            first = max(first, enter)
            last = min(max(first+1, last), leave)
            valid = last > first
            near = [pair for pair in layout['adjacent_pairs']
                    if left-1.2 <= pair['midpoint_x_m'] <= right+1.2 and
                    pair['classification'] != 'obstructed_by_third_column']
            if valid:
                narrowest = first+width[first:last].argmin()
                hit = min(near, key=lambda pair: math.hypot(pair['midpoint_x_m']-x[narrowest],
                                                            pair['midpoint_y_m']-y[narrowest]), default=None)
            else:
                narrowest = None
                hit = None
            # Facing column surfaces at the route's tightest station, allowing
            # for the longitudinal assembly span at that station. The nearby
            # Delaunay pair above is a separate nominal map descriptor.
            station, effective_gap, lower_id, upper_id, surface_gap = (None,)*5
            if valid:
                station = first+clearance[first:last].argmin()
                rear = trace[station]['rear_x_m']
                front = trace[station]['front_x_m']
                dx = np.maximum(np.maximum(rear-columns[:, 0], columns[:, 0]-front), 0.)
                intersects = dx < columns[:, 2]
                span = np.sqrt(np.maximum(0., columns[:, 2]**2-dx**2))
                lower = np.where(intersects & (columns[:, 1] < y[station]), columns[:, 1]+span, -np.inf)
                upper = np.where(intersects & (columns[:, 1] >= y[station]), columns[:, 1]-span, np.inf)
                lower_id = int(lower.argmax()) if lower.max() > -half else None
                upper_id = int(upper.argmin()) if upper.min() < half else None
                effective_gap = float(min(upper.min(), half)-max(lower.max(), -half))
                if lower_id is not None and upper_id is not None:
                    a, b = columns[[lower_id, upper_id]]
                    surface_gap = float(np.linalg.norm(a[:2]-b[:2])-a[2]-b[2])
            bottlenecks.append(dict(map_seed=layout['seed'], barrier=j, section=i,
                                    left_x_m=left, right_x_m=right, traversed=int(valid and last<len(t)),
                                    minimum_sweep_station_x_m=float(x[station]) if station is not None else None,
                                    passage_lower_column=lower_id, passage_upper_column=upper_id,
                                    passage_column_pair_gap_m=surface_gap, effective_cross_section_gap_m=effective_gap,
                                    nearby_column_a=hit['a'] if hit else None, nearby_column_b=hit['b'] if hit else None,
                                    nearby_pair_gap_m=hit['surface_gap_m'] if hit else None,
                                    width_enter_m=float(width[first]) if valid else None,
                                    width_at_narrowest_m=float(width[narrowest]) if valid else None,
                                    pair_0_2_at_narrowest_m=float(pair_a[narrowest]) if valid else None,
                                    pair_1_3_at_narrowest_m=float(pair_b[narrowest]) if valid else None,
                                    sweep_clearance_m=float(clearance[first:last].min()) if valid else None,
                                    recovery_s=row['recovery_s'], recovery_m=row['recovery_m']))
    return dict(initial_expanded=int(expanded[:max(1, np.searchsorted(traveled, task.entry_x))].any()),
                compressed_sections=sum(r['compressed'] for r in rows), recovered_sections=sum(r['recovered'] for r in rows),
                shape_success=int(bool(rows) and all(r['compressed'] and r['recovered'] for r in rows))), rows, bottlenecks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--difficulty', choices=('low', 'medium', 'high'), required=True)
    parser.add_argument('--airframe', choices=('hummingbird', 'differential'), default='hummingbird')
    parser.add_argument('--speed', choices=('conservative', 'fast'), default='conservative')
    parser.add_argument('--formation', choices=('expanded', 'compressed', 'adaptive'), default='adaptive')
    parser.add_argument('--seed', type=int, default=26120800)
    parser.add_argument('--maps', type=int, default=1)
    parser.add_argument('--max-candidates', type=int, help='bound the consecutive seed scan before flight')
    parser.add_argument('--map-file', type=Path)
    parser.add_argument('--map-seed', type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--generate-only', action='store_true')
    mode.add_argument('--video', action='store_true')
    mode.add_argument('--gui', action='store_true', help='run one map in the Isaac Sim desktop viewport')
    parser.add_argument('--playback-speed', type=float, choices=(.8, 1.), default=.8)
    parser.add_argument('--video-success-tail', type=float, default=0., metavar='SECONDS',
                        help='observe the assembly at its final target after successful episode termination')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--override', action='append', default=[])
    args = parser.parse_args()
    if not math.isfinite(args.video_success_tail) or args.video_success_tail < 0.:
        parser.error('--video-success-tail must be finite and nonnegative')
    if args.video_success_tail > 0. and (not args.video or args.checkpoint or args.formation != 'adaptive'):
        parser.error('--video-success-tail requires an adaptive zero-residual video')
    args.trace = True
    args.output.mkdir(parents=True, exist_ok=True)
    task = 'NetForestRandomDifferential' if args.airframe == 'differential' else 'NetForestRandomLoaded'
    cfg = evaluation_config(1, args.video, task, task_overrides=[
        f'task.forest.difficulty={args.difficulty}', f'task.forest.speed={args.speed}',
        *(f'task.{entry}' for entry in args.override),
        'viewer.resolution=[1920,1080]' if args.video else 'viewer.resolution=[960,540]',
        *(['headless=false', '+gym_viewport=true', '+task.sim.enable_scene_query_support=true'] if args.gui else [])])
    if args.max_candidates is not None:
        if args.max_candidates < args.maps:
            parser.error('--max-candidates must be at least --maps')
        cfg.task.random_forest.maximum_candidate_count = args.max_candidates
    suite = json.loads(args.map_file.read_text()) if args.map_file else make_suite(cfg.task, args.seed, args.maps)
    layouts = [m for m in suite['maps'] if args.map_seed is None or m['seed'] == args.map_seed]
    if args.map_file is None:
        legacy.save_json(args.output/'maps.json', suite)
    if not layouts or len(suite['maps']) != suite['requested']:
        sys.exit(f"Found {len(suite['maps'])}/{suite['requested']} maps after {suite['attempted']} candidates: "
                 f"{suite['rejection_reasons']}")
    if args.generate_only:
        return
    if (args.video or args.gui) and len(layouts) != 1:
        parser.error('Select one map for a live viewport or video')
    plans, records = [], []
    for layout in layouts:
        try:
            plans.append((layout, RandomForestTrajectory(restore_path(cfg.task, layout), cfg.task, args.formation)))
        except ValueError as error:
            records.append(dict(map_seed=layout['seed'], status='planning_failure', first_failure=str(error), complete_success=0))
    legacy.save_json(args.output/'planning.json', [dict(seed=m['seed'], **r.diagnostics()) for m,r in plans])
    cfg.task.env.num_envs = len(plans)
    (args.output/'config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))
    version = None
    if plans:
        app = init_simulation_app(cfg)
        atexit.register(app.close)
        try:
            from omni_drones.envs.transport.net_forest_random import NetForestRandomLoaded

            flown, version = legacy.simulate(cfg, plans, args, collect=sample, environment=NetForestRandomLoaded,
                                             render_frame=render_frame, video_stride=2, setup_video=setup_video,
                                             success_tail_s=args.video_success_tail,
                                             advance_video=lambda env: env.rotor_visuals.advance(env.dt),
                                             playback_speed=args.playback_speed,
                                             viewport_frame=render_viewport if args.gui else None,
                                             app_running=app.is_running if args.gui else None)
        except Exception:
            traceback.print_exc()
            raise
        narrow, bottlenecks = [], []
        for row, (layout, _) in zip(flown, plans):
            trace_path = args.output/str(layout['seed'])/'trace.csv'
            with trace_path.open(newline='') as stream:
                trace = [{key: float(value) for key,value in entry.items()} for entry in csv.DictReader(stream)]
            shape, sections, passes = formation_result(trace, cfg.task, layout)
            narrow.extend(sections)
            bottlenecks.extend(passes)
            row.update(**shape, physical_success=int(row['complete_success']))
            row['first_contact_s'] = next((entry['time_s'] for entry in trace if entry['clearance_m'] <= 0.), None)
            row['complete_success'] = int(row['physical_success'] and row['initial_expanded'] and row['shape_success'])
            if row['physical_success'] and not row['complete_success']:
                row['first_failure'] = 'formation'
        legacy.save_csv(args.output/'sections.csv', narrow)
        legacy.save_csv(args.output/'bottlenecks.csv', bottlenecks)
        records.extend(flown)
    legacy.save_csv(args.output/'episodes.csv', sorted(records, key=lambda row: row['map_seed']))
    legacy.save_json(args.output/'summary.json', dict(isaac_sim=version, count=len(records),
                     complete=sum(r['complete_success'] for r in records),
                     flight_pass=sum(r.get('physical_success', 0) for r in records)))
    print((args.output/'summary.json').read_text(), flush=True)
    if plans:
        atexit.unregister(app.close)
        app.close()


if __name__ == '__main__':
    main()
