"""Summarize suspended-ball capture and plot the measured speed and angle envelope."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def plot_events(folder):
    path = folder/'trace.csv'
    if not path.is_file():
        return
    rows = read(path)
    def values(key):
        return np.array([float(row[key]) for row in rows])

    time = values('time_s')
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(9, 9), layout='constrained')
    axes[0].plot(time, values('tension_n'), label='Candidate tension')
    axes[0].plot(time, values('applied_tension_n'), '--', label='Applied tension')
    force = np.linalg.norm([values(f'contact_f_{axis}') for axis in 'xyz'], axis=0)
    axes[0].plot(time, force, label='Net–ball contact force')
    axes[0].axhline(.45, color='.4', linestyle=':', label='Break threshold')
    axes[0].set_ylabel('Force (N)')
    vx, vy, vz = (values(f'v_{a}') for a in 'xyz')
    axes[1].plot(time, np.sqrt(vx**2+vy**2+vz**2), label='Speed')
    axes[1].plot(time, np.linalg.norm([values(f'ref_v_{axis}') for axis in 'xyz'], axis=0),
                 '--', label='Reference speed')
    axes[1].plot(time, vz, label='Vertical velocity')
    axes[1].set_ylabel('Velocity (m/s)')
    axes[2].plot(time, np.rad2deg(np.arctan2(vz, np.hypot(vx, vy))), label='Flight path elevation')
    axes[2].plot(time, values('fitted_tilt_deg'), label='Fitted net tilt')
    axes[2].set_ylabel('Angle (deg)')
    axes[3].plot(time, values('attachment_m'), label='Tether endpoint error')
    limit = OmegaConf.load(folder/'config.yaml').task.assessment.max_attachment_m
    axes[3].axhline(limit, color='.4', linestyle=':', label='Acceptance limit')
    axes[3].set(xlabel='Simulation time (s)', ylabel='Deviation (m)')
    for axis in axes:
        for key, color in (('contact_step', '#d38724'), ('break_step', '#b84926'),
                           ('support_step', '#5250a2'), ('recovery_step', '#227760')):
            step = int(float(rows[-1][key]))
            if 0 < step < len(rows):
                axis.axvline(time[step], color=color, alpha=.6)
        axis.legend(loc='best')
        axis.grid(alpha=.22)
    fig.savefig(folder/'events.png', dpi=160)
    plt.close(fig)


def summarize(root):
    results = []
    events = []
    stages = ('baseline', 'development', 'development-2', 'development-3', 'development-4', 'development-distance',
              'velocity-split', 'combination', 'refinement', 'refinement2', 'holdout', 'holdout-fine', 'fine', 'paired-nominal',
              'controls', 'video')
    for stage in stages:
        for path in sorted((root/stage).rglob('episodes.csv')):
            rows = read(path)
            dt = json.loads(path.with_name('summary.json').read_text())['dt_s']
            task = OmegaConf.load(path.with_name('config.yaml')).task
            recovery_seconds = task.assessment.recovery_seconds
            count = sum(float(r['complete_success']) == 1 for r in rows)
            event_fields = ('contact_speed_m_s', 'contact_horizontal_m_s', 'contact_vz_m_s',
                            'contact_climb_deg', 'contact_fitted_tilt_deg', 'contact_local_tilt_deg',
                            'contact_drone_height_range_m', 'peak_penetration_m', 'peak_attachment_m',
                            'closest_center_distance_m', 'closest_center_speed_m_s', 'residual_saturation_fraction')
            stats = {}
            for field in event_fields:
                data = [float(r[field]) for r in rows if r.get(field) and
                        (not field.startswith('closest_center') or not float(r['contact_step']))]
                if data:
                    stats[field] = dict(mean=float(np.mean(data)), min=min(data), max=max(data))
            case = str(path.parent.relative_to(root/stage))
            speed_pass = [float(r['contact_speed_m_s'] or 0) > 4.5 for r in rows]
            row = dict(stage=stage, case=case, episodes=len(rows), complete=count,
                       speed_pass=sum(speed_pass), high_speed_complete=sum(
                           passed and float(r['complete_success']) == 1 for r, passed in zip(rows, speed_pass)),
                       reference_mid_speed_m_s=math.hypot(*(task.trajectory.get(f'mid_v{a}_m_s', 0.) for a in 'xyz')),
                       contact=sum(float(r['contact_step']) > 0 for r in rows),
                       broken=sum(float(r['break_step']) > 0 for r in rows),
                       attributed_breaks=sum(float(r['break_due_to_contact']) > 0 for r in rows),
                       supported=sum(float(r['support_step']) > 0 for r in rows),
                       recovered=sum(float(r['recovery_step']) > 0 for r in rows),
                       first_failures=dict(Counter(r['first_failure'] for r in rows if r.get('first_failure'))),
                       events=stats)
            results.append(row)
            for trial in rows:
                def time_of(field):
                    step = float(trial.get(field) or 0)
                    return step*dt if step else None

                confirmed = time_of('recovery_step')
                contact, broken = time_of('contact_step'), time_of('break_step')
                events.append(dict(stage=stage, case=case, seed=trial['seed'],
                                   dt_s=dt, first_contact_s=contact, slack_s=time_of('first_slack_step'),
                                   reload_s=time_of('first_reload_step'), break_s=broken,
                                   contact_to_break_s=broken-contact if contact is not None and broken is not None else None,
                                   last_contact_before_break_s=time_of('last_contact_before_break_step'),
                                   support_confirmed_s=time_of('support_step'),
                                   recovery_interval_start_s=(confirmed-(math.ceil(recovery_seconds/dt)-1)*dt if confirmed else None),
                                   recovery_confirmed_s=confirmed, termination_s=time_of('episode_len'),
                                   first_limit_s=time_of('first_limit_step'), first_failure=trial.get('first_failure'),
                                   peak_penetration_m=trial.get('peak_penetration_m'),
                                   contact_speed_m_s=trial.get('contact_speed_m_s'),
                                   speed_pass=int(float(trial.get('contact_speed_m_s') or 0) > 4.5),
                                   high_speed_complete=int(float(trial.get('contact_speed_m_s') or 0) > 4.5
                                                           and float(trial['complete_success']) == 1),
                                   complete_success=trial['complete_success']))
            if stage in ('fine', 'video', 'paired-nominal'):
                plot_events(path.parent)
    (root/'comparison.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
    if events:
        with (root/'events.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(events[0]))
            writer.writeheader()
            writer.writerows(events)

    data = [row for row in results if row['stage'] == 'holdout' and 'contact_fitted_tilt_deg' in row['events']]
    if not data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), sharey=True, layout='constrained')
    counts = [row['complete']/row['episodes'] for row in data]
    for axis, key, label in zip(axes, ('contact_speed_m_s', 'contact_climb_deg'),
                                ('Speed at first contact (m/s)', 'Flight path elevation at first contact (deg)')):
        x = [row['events'][key]['mean'] for row in data]
        y = [row['events']['contact_fitted_tilt_deg']['mean'] for row in data]
        dots = axis.scatter(x, y, c=counts, cmap='viridis', vmin=0, vmax=1, s=68)
        labels = {'baseline': ('Baseline', (6, -12)), 'speed5': ('Speed pass', (-10, 12)),
                  'speed6': ('Speed failure', (-14, -14)), 'combined2': ('24° command', (-24, -15)),
                  'combined_pitch27': ('27° command', (-58, 2)),
                  'combined_pitch28': ('28° command', (-20, 13)), 'combined3': ('Faster combination', (10, 5))}
        if key == 'contact_climb_deg':
            labels['climb3'] = ('Steep climb', (-68, 12))
        for cx, cy, row in zip(x, y, data):
            if row['case'] in labels:
                text, offset = labels[row['case']]
                axis.annotate(text, (cx, cy), xytext=offset, textcoords='offset points', fontsize=8)
            else:
                axis.annotate(row['case'], (cx, cy), xytext=(5, 5), textcoords='offset points', fontsize=8)
        axis.set_xlabel(label)
        axis.margins(x=.10, y=.08)
        axis.grid(alpha=.22)
    axes[0].set_ylabel('Fitted net tilt at first contact (deg)')
    fig.colorbar(dots, ax=axes, label='Complete pass fraction')
    fig.savefig(root/'boundary.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    summarize(parser.parse_args().root)
