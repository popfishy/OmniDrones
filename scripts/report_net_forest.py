"""Summarize paired forest trials and plot the representative flight traces."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def evaluate_folder(folder):
    stats = json.loads((folder/'summary.json').read_text())
    rows = read_csv(folder/'episodes.csv')
    plans = json.loads((folder/'planning.json').read_text())
    assert len(rows) == stats['map_count']
    passed = [row for row in rows if float(row['complete_success'])]
    assert len(passed) == stats['complete']
    metrics = {}
    for key in ('mean_forward_m_s','transit_seconds','peak_speed_m_s','minimum_clearance_m','minimum_spacing_m',
                'peak_flight_attachment_m','minimum_width_m','entry_width_m','exit_width_m'):
        values = [float(r[key]) for r in passed]
        metrics[key] = dict(min=min(values), max=max(values), mean=mean(values)) if values else None
    return {**stats, 'failures': dict(Counter(r['first_failure'] for r in rows if r['first_failure'])),
            'successful_metrics': metrics,
            'map_density_per_100_m2': [min(p['cylinders_per_100_m2'] for p in plans),
                                        max(p['cylinders_per_100_m2'] for p in plans)]}, rows, plans


def plot(folder, output):
    layout = json.loads((folder/'maps.json').read_text())['maps'][0]
    rows = read_csv(folder/str(layout['seed'])/'trace.csv')
    t = np.array([float(row['time_s']) for row in rows])

    def signal(name):
        return np.array([float(row[name]) for row in rows])

    fig, axes = plt.subplots(4, 1, figsize=(10, 9), layout='constrained')
    route, velocity, clearance, formation = axes
    for x, y, radius, _ in layout['cylinders']:
        route.add_patch(plt.Circle((x,y), radius, facecolor='#d1b498', edgecolor='#795e43', linewidth=.6))
    route.plot(signal('ref_pos_x'), signal('ref_pos_y'), '--', color='#328772', label='Reference')
    route.plot(signal('pos_x'), signal('pos_y'), color='#253f86', label='Measured')
    route.axvline(layout['entry_x_m'], color='grey', linestyle=':')
    route.axvline(layout['exit_x_m'], color='grey', linestyle=':')
    route.set(xlabel='Longitudinal position (m)', ylabel='Lateral position (m)', ylim=(-8.3,8.3), aspect='equal')
    route.legend(loc='upper right')
    velocity.plot(t, signal('ref_vel_x'), '--', label='Reference', color='#328772')
    velocity.plot(t, signal('vel_x'), label='Measured', color='#253f86')
    velocity.set_ylabel('Forward speed (m/s)')
    velocity.legend()
    clearance.plot(t, signal('clearance_m'), label='Swept cylinder clearance', color='#253f86')
    clearance.axhline(.025, color='#994044', linestyle=':', label='Clearance limit')
    clearance.set_ylabel('Clearance (m)')
    clearance.legend(loc='upper right')
    formation.plot(t, signal('width_m'), label='Occupied width')
    formation.plot(t, signal('spacing_m'), label='Minimum drone spacing')
    formation.axhline(.60, color='#994044', linestyle=':', label='Spacing limit')
    formation.set(xlabel='Simulation time (s)', ylabel='Formation size (m)')
    formation.legend()
    for axis in axes[1:]:
        axis.set_xlim(t[0], t[-1])
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    results = {}
    for level in ('low','medium','high'):
        root = args.root/'holdout'/level
        results[level] = {}
        common = None
        fast = 'fast_checked' if (root/'fast_checked/summary.json').exists() else 'fast'
        for mode in ('conservative', fast, 'frozen_policy'):
            folder = root/mode
            if not (folder/'summary.json').exists():
                continue
            stats, rows, plans = evaluate_folder(folder)
            starts = [[r.get(key) for key in ('map_seed','start_x_m','start_y_m')] for r in rows]
            paths = [p.get('control_points_m') for p in plans]
            keys = (starts, paths)
            if common is None:
                common = keys
            if common != keys:
                raise ValueError(f'Unmatched starts or spatial references in {folder}')
            results[level][mode] = stats
    for folder in sorted((args.root/'video').glob('*')):
        if (folder/'summary.json').is_file():
            plot(folder,folder/'tracking.png')
    (args.root/'comparison.json').write_text(json.dumps(results,indent=2)+'\n')
    print({k:{m:v['complete'] for m,v in x.items()} for k,x in results.items()})


if __name__ == '__main__':
    main()
