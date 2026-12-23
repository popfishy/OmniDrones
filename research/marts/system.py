"""S-turn clearance on the FAST scan and nonblocking retargeting in Isaac Sim."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time
import traceback

import numpy as np

from research.marts.map import astar, margins, scan
from research.marts.planner import norm, plan, transport, violations
from research.marts.reproduce import new_folder, safe, save


def revised(original, switch):
    boundary = np.stack([original.curve(switch, order) for order in range(4)])
    route = plan([boundary[0, 0], [3., .35, 2.], [5., .8, 2.]],
                 dict(original.params, RelCostTol=.001), boundary)
    error = max(np.abs(route.curve(0., order) - boundary[order]).max() for order in range(4))
    stats = route.audit()
    if violations(stats) or error > 1e-6:
        raise ValueError(f'Infeasible replan: {violations(stats)}, boundary error {error}')
    return route, stats, float(error), time.perf_counter()


class Retarget:
    def __init__(self, original, pool):
        self.original = original
        self.pool = pool
        self.events = {'switched': False, 'lookahead_ms': 99, 'goal': [5., .8, 2.]}

    def __call__(self, index, times, positions):
        if index == 567:
            self.start = time.perf_counter()
            self.pending = self.pool.submit(revised, self.original, .6)
        if 567 < index <= 600:
            time.sleep(max(0., self.start + times[index] - times[567] - time.perf_counter()))
        if index == 600:
            self.events['ready'] = self.pending.done()
            if self.pending.done():
                route, stats, jump, finish = self.pending.result()
                self.events.update(elapsed_ms=(finish - self.start) * 1000, max_jump=jump, audit=stats)
                if finish - self.start <= .099:
                    self.events.update(switched=True, switch_s=float(times[index]))
                    return route.sample(times[index:] - times[index])
        return None


def system(folder):
    from research.marts.simulation import Scene, run, summarize

    masses = np.array([.2])
    scene = Scene(masses)
    original = transport()
    with ThreadPoolExecutor(max_workers=1) as pool:
        retarget = Retarget(original, pool)
        times, history = run(scene, original, masses, ['P2'], [1], monitor=retarget, duration=8.)
        result = summarize(times, history[:, 0], .2, False)
        save(folder / 'retarget.json', dict(**retarget.events, **result, passed=retarget.events['switched'] and safe(result)))
    tree = scan()
    path = astar(tree)
    points = np.vstack((path[:-4:10], path[-1]))
    route = transport(weight=80., points=points)
    stats = route.audit()
    samples = route.sample(np.arange(0., route.duration, .003))
    clearance = margins(tree, samples['load'], samples['pos']).min(axis=0)
    if violations(stats) or clearance.min() < .05:
        raise ValueError(f'Invalid obstacle route: {violations(stats)}, clearances {clearance}')
    trace = []

    def observe(index, times, positions):
        trace.append(positions[0].copy())

    times, history = run(scene, route, masses, ['P2'], [1], monitor=observe)
    result = summarize(times, history[:, 0], .2, False)
    positions = np.array(trace)
    measured = margins(tree, positions[:, 3], positions[:, :3]).min(axis=0)
    save(folder / 'scan.json', dict(**result, audit=stats, planned_margin=clearance.tolist(),
         measured_margin=measured.tolist(), waypoints=points.tolist(), params=route.params,
         length=float(norm(np.diff(positions[:, 3], axis=0)).sum()),
         passed=bool(safe(result) and measured.min() >= .05)))
    np.save(folder / 'scan.npy', route.rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    destination = new_folder(args.output)
    os.environ['DISPLAY'] = ''
    from omni_drones import init_simulation_app
    app = init_simulation_app({'headless': True})
    try:
        system(destination)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()
