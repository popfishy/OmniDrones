"""Run independent MARTS planning checks and PhysX closed-loop experiments."""

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import traceback
from zoneinfo import ZoneInfo

import numpy as np

from research.marts.build import CACHE, REVISION, build
from research.marts.planner import plan, transport, violations


ROOT = Path(__file__).resolve().parents[2]
ZONE = ZoneInfo('Asia/Shanghai')


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def new_folder(path):
    if path.exists():
        path = path / datetime.now(ZONE).strftime('run-%H%M%S-%f')
    path.mkdir(parents=True, exist_ok=False)
    return path


def safe(row):
    return (row['max_length_error_m'] <= .005 and row['balance_fraction'] <= .02
            and row['min_tension_N'] >= .24 and row['max_tension_N'] <= 2.4
            and row['max_tilt_rad'] <= 1.05 and row['max_rate_rad_s'] <= 2.7
            and row['min_separation_m'] >= 1.2 and row['drone_peak_m_s'] <= 6.
            and row['min_height_m'] > .04 and row['terminal_m'] < .1
            and row['load_rmse_m'] < .1 and row['drone_rmse_m'] < .1)


def tuned(mass, key, goal):
    weight = 81000. if key == 'max_acc' and goal == 7.7 else 525.
    best = None
    for _ in range(6):
        candidate = transport(mass, float(weight), dense=key == 'max_acc' or goal >= 4.)
        stats = candidate.audit()
        distance = abs(stats[key] - goal)
        score = (bool(violations(stats)), distance)
        if best is None or score < best[0]:
            best = score, candidate
        if distance < .01:
            break
        weight *= np.clip((goal / stats[key])**(8 if key == 'max_speed' else 4), .3, 15.)
    if best[0][1] > .03:
        return candidate
    return best[1]


def experiments(folder, stage):
    from research.marts.simulation import Scene, run, summarize

    modes = np.repeat(['P2', 'P1', 'P0'], 5)
    repeats = np.tile(np.arange(5), 3)
    masses = np.full(len(modes), .2)
    scene = Scene(masses)
    passed = []
    rejected = []
    with (folder / 'episodes.csv').open('x', newline='') as stream:
        writer = None

        def evaluate(name, route, mass=.2, hover=False, start=0, target=None):
            nonlocal writer
            stats = route.audit()
            problems = violations(stats)
            if target and abs(stats[target[0]] - target[1]) > .03:
                problems.append('target_mismatch')
            save(folder / f'{name}.json', dict(params=route.params, audit=stats, violations=problems, target=target))
            if problems:
                rejected.append(name)
                print('REJECT', name, problems, flush=True)
                return []
            np.save(folder / f'{name}.npy', route.rows)
            masses.fill(mass)
            actual = scene.view.get_masses().copy()
            actual[scene.payloads] = mass
            scene.view.set_masses(actual, scene.all_ids)
            if not np.allclose(scene.view.get_masses()[scene.payloads], mass):
                raise RuntimeError('Payload mass did not update')
            times, history = run(scene, route, masses, modes, repeats + start, hover)
            results = []
            for slot, mode in enumerate(modes):
                row = dict(case=name, mode=mode, repeat=int(repeats[slot] + start),
                           actual_mass=mass, planned_mass=route.params['MassL'],
                           **summarize(times, history[:, slot], mass, hover))
                row['safe'] = safe(row)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                if mode == 'P2':
                    results.append(row)
            stream.flush()
            print(name, 'P2 safe', sum(row['safe'] for row in results), '/', len(results), flush=True)
            return results

        nominal = transport()
        check = evaluate('hover', nominal, hover=True)
        if not check or not all(row['safe'] for row in check):
            raise RuntimeError('Hover physics gate failed; inspect episodes.csv')
        for start in (0, 5):
            passed.extend(evaluate(f'nominal_{start}', nominal, start=start, target=('max_speed', 3.5)))
        if sum(row['safe'] for row in passed) < 9:
            raise RuntimeError('Nominal transport gate failed; inspect episodes.csv')
        if stage == 'all':
            for grams in (100, 125, 150, 175, 200):
                for start in (0, 5):
                    if grams == 200 and start == 0:
                        continue
                    evaluate(f'weigh_{grams}_{start}', nominal, grams / 1000, True, start)
            for grams in (140, 160, 180, 220, 240, 260):
                evaluate(f'uncertainty_{grams}', tuned(grams/1000, 'max_speed', 3.5), target=('max_speed', 3.5))
            for grams, speeds in [(100, [4.4, 4.5, 4.55, 4.6]), (150, [4., 4.1, 4.15, 4.2]),
                                  (200, [3.6, 3.7, 3.75, 3.8])]:
                for speed in speeds:
                    evaluate(f'speed_{grams}_{speed}', tuned(grams/1000, 'max_speed', speed),
                             grams/1000, target=('max_speed', speed))
            for acceleration in (4.9, 6.3, 7.7, 9.1):
                evaluate(f'acc_{acceleration}', tuned(.1, 'max_acc', acceleration), .1,
                         target=('max_acc', acceleration))
            evaluate('s_waypoints', transport(points=[[0, 0, 2], [3, 1, 2], [6, -1, 2], [9, 0, 2]]))
    return dict(nominal_pass=sum(row['safe'] for row in passed), rejected=rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['planner', 'smoke', 'all'], default='smoke')
    parser.add_argument('--output', type=Path, default=ROOT / 'quality_reports' /
                        datetime.now(ZONE).strftime('%y-%m-%d-marts_reproduction'))
    args = parser.parse_args()
    if shutil.disk_usage(ROOT).free < 30_000_000_000:
        raise RuntimeError('Less than 30 GB available')
    folder = new_folder(args.output)
    print('Output:', folder, flush=True)
    metadata = dict(start=datetime.now(ZONE).isoformat(), stage=args.stage, upstream=REVISION,
                    physics_ms=1, control_ms=3, motor_tau_ms=15, seed=13201)
    save(folder / 'run.json', metadata)
    if not (CACHE / 'export').exists():
        build(CACHE / 'lib', CACHE / 'export')
    example = plan()
    save(folder / 'upstream.json', dict(params=example.params, audit=example.audit()))
    if args.stage != 'planner':
        os.environ['DISPLAY'] = ''
        from omni_drones import init_simulation_app
        app = init_simulation_app({'headless': True})
        try:
            metadata.update(experiments(folder, args.stage))
        except Exception:
            metadata['error'] = traceback.format_exc()
            traceback.print_exc()
            raise
        finally:
            metadata['end'] = datetime.now(ZONE).isoformat()
            save(folder / 'run.json', metadata)
            app.close()
    else:
        metadata['end'] = datetime.now(ZONE).isoformat()
        save(folder / 'run.json', metadata)


if __name__ == '__main__':
    main()
