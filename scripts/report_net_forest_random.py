"""Summarize matched forest runs and plot observed flight and map geometry."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from omegaconf import OmegaConf

from eval_net_forest import save_csv, save_json
from eval_net_forest_random import formation_result


LEVELS = ('low', 'medium', 'high')


def read_csv(path, numeric=False):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if numeric:
        return [{key: float(value) for key, value in row.items()} for row in rows]
    return rows


def charts(folder, layout):
    trace = read_csv(folder/'trace.csv', numeric=True)

    def values(key):
        return np.array([row[key] for row in trace])

    fig, ax = plt.subplots(figsize=(12, 3.3), layout='constrained')
    for x, y, radius, _ in layout['cylinders']:
        ax.add_patch(Circle((x, y), radius, color='#65544b', zorder=3))
    for i, (left, right) in enumerate(layout['barriers_m'], 1):
        ax.axvspan(left, right, alpha=.15, color='#d1583b')
        widths = layout.get('barrier_min_cross_section_m')
        text = f'{i} · {widths[i-1]:.2f} m' if widths else str(i)
        ax.text((left+right)/2, 4.1, text, color='#9e3a26', ha='center', fontsize=8)
    for segment in layout['narrow_sections']:
        ax.hlines(-4.15, segment['enter_x_m'], segment['leave_x_m'], color='#aa2217', linewidth=3)
        ax.hlines(-4.15, segment['leave_x_m'], segment['recover_by_x_m'], color='#4c875f', linewidth=3)
    ax.plot(values('ref_pos_x'), values('ref_pos_y'), '--', linewidth=1.5, label='Reference')
    ax.plot(values('pos_x'), values('pos_y'), linewidth=1.1, label='Measured')
    # Draw measured planar bounding boxes at three points through each interval.
    for segment in layout['narrow_sections']:
        for x in np.linspace(segment['enter_x_m'], segment['leave_x_m'], 3):
            i = abs(values('pos_x')-x).argmin()
            left, right = trace[i]['rear_x_m'], trace[i]['front_x_m']
            measured = trace[i]
            lower = measured.get('lower_y_m', measured['pos_y']-measured['width_m']/2)
            upper = measured.get('upper_y_m', measured['pos_y']+measured['width_m']/2)
            ax.plot([left,right,right,left,left], [lower,lower,upper,upper,lower], color='#138389', alpha=.38)
    for x in (layout['entry_x_m'], layout['exit_x_m']):
        ax.axvline(x, color='#7e8484', linestyle=':', linewidth=.8)
    ax.set(xlabel='x (m)', ylabel='y (m)', xlim=(-20, 19), ylim=(-4.55, 4.55), aspect='equal')
    ax.legend(loc='lower left')
    fig.savefig(folder/'map.png', dpi=180)
    plt.close(fig)

    t = values('time_s')
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True, layout='constrained')
    width, pairs, dynamics = axes
    width.plot(t, values('width_m'), label='Measured width')
    width.plot(t, 1.32+(values('scale')-.6)/.4*(1.78-1.32), '--', label='Command-equivalent width')
    width.axhline(1.4, color='0.55', linestyle=':')
    width.axhline(1.7, color='0.55', linestyle=':')
    width.set_ylabel('Width (m)')
    pairs.plot(t, values('pair_0_2_m'), label='Pair 1–3')
    pairs.plot(t, values('pair_1_3_m'), label='Pair 2–4')
    pairs.plot(t, values('spacing_m'), '--', label='All-pairs minimum')
    pairs.axhline(.60, color='0.55', linestyle=':')
    pairs.set_ylabel('Aircraft distance (m)')
    dynamics.plot(t, values('vel_x'), label='Measured')
    dynamics.plot(t, values('ref_vel_x'), '--', label='Reference')
    dynamics.set(ylabel='Forward speed (m/s)', xlabel='Simulation time (s)')
    other = dynamics.twinx()
    measured_clearance = values('clearance_m')
    other.plot(t, measured_clearance, color='#84519e', linewidth=1, label='Swept clearance')
    other.axhline(.025, color='#84519e', linestyle=':', linewidth=1)
    other.set_ylabel('Swept clearance (m)', color='#84519e')
    other.legend(loc='lower right')
    for ax in axes:
        for segment in layout['narrow_sections']:
            a, b = np.searchsorted(np.maximum.accumulate(values('pos_x')), [segment['enter_x_m'], segment['leave_x_m']])
            if a < len(t):
                ax.axvspan(t[a], t[min(b,len(t)-1)], color='#d1583b', alpha=.10)
        ax.grid(alpha=.2)
        ax.legend(loc='upper right')
    fig.savefig(folder/'tracking.png', dpi=180)
    plt.close(fig)


def reprocess(run, layouts):
    rows = read_csv(run/'episodes.csv')
    task = OmegaConf.load(run/'config.yaml').task
    sections, bottlenecks = [], []
    for row in rows:
        seed = int(row['map_seed'])
        trace_path = run/str(seed)/'trace.csv'
        if trace_path.exists():
            trace = read_csv(trace_path, numeric=True)
            shape, segments, passes = formation_result(trace, task, layouts[seed])
            for key, value in shape.items():
                if int(row[key]) != value:
                    raise ValueError(f'{run} map {seed}: saved shape telemetry disagrees on {key}')
            row['first_contact_s'] = next((entry['time_s'] for entry in trace if entry['clearance_m'] <= 0.), None)
            sections.extend(segments)
            bottlenecks.extend(passes)
    save_csv(run/'episodes.csv', rows)
    save_csv(run/'sections.csv', sections)
    save_csv(run/'bottlenecks.csv', bottlenecks)
    return rows


def summarize(root):
    result = {}
    for level in LEVELS:
        difficulty = root/'holdout'/level
        suite_path = difficulty/'maps.json'
        if not suite_path.exists():
            continue
        suite = json.loads(suite_path.read_text())
        maps = {m['seed']: m for m in suite['maps']}
        paired = {}
        for speed in ('conservative', 'fast'):
            run = difficulty/speed
            if (run/'episodes.csv').exists():
                paired[speed] = {int(r['map_seed']): r for r in reprocess(run, maps) if int(r['complete_success'])}
            if speed == 'fast' and (run/'episodes.csv').exists():
                for seed, layout in maps.items():
                    folder = run/str(seed)
                    if (folder/'trace.csv').exists():
                        charts(folder, layout)
        row = dict(map_count=len(maps), attempted=suite['attempted'], rejection_reasons=suite['rejection_reasons'])
        for speed, cases in paired.items():
            outcome = [float(r['mean_forward_m_s']) for r in cases.values()]
            row[speed] = dict(complete=len(cases), mean_forward_m_s=float(np.mean(outcome)) if outcome else None,
                              min_forward_m_s=min(outcome, default=None), max_forward_m_s=max(outcome, default=None))
        if len(paired) == 2:
            both = sorted(paired['conservative'].keys() & paired['fast'].keys())
            rows = [dict(map_seed=seed, **{s+'_transit_s': float(paired[s][seed]['transit_seconds']) for s in paired}) for seed in both]
            times = {s: float(np.mean([r[s+'_transit_s'] for r in rows])) for s in paired} if rows else {}
            row['paired'] = dict(maps=len(both), **times)
            save_csv(difficulty/'paired_transit.csv', rows)
        result[level] = row
    save_json(root/'comparison.json', result)
    for level in LEVELS:
        suite = json.loads((root/'development'/level/'maps.json').read_text())
        layouts = {m['seed']: m for m in suite['maps']}
        runs = list((root/'development'/level).glob('*')) + list((root/'video').glob(level+'-*'))
        for run in runs:
            if (run/'episodes.csv').exists():
                for row in reprocess(run, layouts):
                    seed = int(row['map_seed'])
                    folder = run/str(seed)
                    if (folder/'trace.csv').exists():
                        charts(folder, layouts[seed])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    summarize(parser.parse_args().report)
