"""Summarize measured speed and width in the DifferentialUAV forest trials."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf


def csv_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def interval_metrics(time, xy, selection):
    """Measure the longest consecutive sampled interval, counting elapsed time between samples."""
    indices = np.flatnonzero(selection)
    if not indices.size:
        return dict(time_s=0., distance_m=0., start_s=None, stop_s=None)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    i = max(runs, key=lambda run: time[run[-1]]-time[run[0]])
    return dict(time_s=float(time[i[-1]]-time[i[0]]),
                distance_m=float(np.linalg.norm(np.diff(xy[i], axis=0), axis=1).sum()),
                start_s=float(time[i[0]]), stop_s=float(time[i[-1]]))


def measure(run, row):
    task = OmegaConf.load(run/'config.yaml').task
    trace_path = run/row['map_seed']/'trace.csv'
    a = np.genfromtxt(trace_path, delimiter=',', names=True)
    t, xy = a['time_s'], np.column_stack((a['pos_x'], a['pos_y']))
    vx, vy = a['vel_x'], a['vel_y']
    speed = np.hypot(vx, vy)
    reference = np.hypot(a['ref_vel_x'], a['ref_vel_y'])
    inlet = xy[:, 0] < task.entry_x
    outlet = a['rear_x_m'] > task.exit_x
    inside = ~(inlet | outlet)
    peak = int(speed.argmax())
    peak_zone = 'inlet' if inlet[peak] else 'outlet' if outlet[peak] else 'forest'
    sections = csv_rows(run/'sections.csv')
    summary = dict(stage=run.parent.name, case=run.name, **row,
                   trace_path=str(trace_path.relative_to(run.parents[1])),
                   open_speed_setting_m_s=task.forest.open_speed_m_s if task.forest.get('open_speed_m_s') is not None
                   else 1.18*task.forest.speed_scale,
                   reference_peak_m_s=float(reference.max()), horizontal_peak_m_s=float(speed[peak]),
                   horizontal_peak_time_s=float(t[peak]), horizontal_peak_x_m=float(xy[peak, 0]),
                   horizontal_peak_zone=peak_zone,
                   motor_peak_after_settling_fraction=float(a['peak_motor_fraction'][t >= 2.8].max())
                   if 'peak_motor_fraction' in a.dtype.names else None)
    if 'raw_vel_x' in a.dtype.names:
        raw = np.hypot(a['raw_vel_x'], a['raw_vel_y'])
        summary['raw_horizontal_peak_m_s'] = float(raw.max())
    entry, end = np.flatnonzero(a['entered']), np.flatnonzero(a['exited'])
    if entry.size and end.size:
        first, final = entry[0], end[0]
        summary['measured_net_mean_forward_m_s'] = float((xy[final, 0]-xy[first, 0])/(t[final]-t[first]))
    for label, mask in (('all', np.ones(len(t), dtype=bool)), ('inlet', inlet), ('forest', inside), ('outlet', outlet)):
        summary[f'{label}_horizontal_peak_m_s'] = float(speed[mask].max()) if mask.any() else None
        for key, value in interval_metrics(t, xy, mask & (speed >= 4.75)).items():
            summary[f'{label}_95pct_{key}'] = value
    reached_x = np.maximum.accumulate(xy[:, 0])
    details = []
    for section in sections:
        j, k = np.searchsorted(reached_x, [float(section['enter_x_m']), float(section['leave_x_m'])])
        if j < k < len(a):
            details.append(dict(stage=run.parent.name, case=run.name, **section,
                                enter_s=float(t[j]), leave_s=float(t[k]), elapsed_s=float(t[k]-t[j]),
                                horizontal_mean_m_s=float(np.trapz(speed[j:k+1], t[j:k+1])/(t[k]-t[j])),
                                horizontal_min_m_s=float(speed[j:k+1].min()),
                                horizontal_peak_m_s=float(speed[j:k+1].max())))
    return summary, details, a


def plot_pair(a, b, sections, label, path):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 8), layout='constrained')
    for trace, name, color in ((a, 'Conservative baseline', '#706d6c'), (b, label, '#15697f')):
        x = trace['pos_x']
        axes[0].plot(x, np.hypot(trace['vel_x'], trace['vel_y']), label=name, color=color)
        axes[0].plot(x, np.hypot(trace['ref_vel_x'], trace['ref_vel_y']), '--', alpha=.55, color=color)
        axes[1].plot(x, trace['width_m'], label=name, color=color)
        axes[2].plot(x, trace['clearance_m'], label=name, color=color)
    for ax, y, threshold in zip(axes, ('Horizontal speed (m/s)', 'Formation width (m)', 'Swept clearance (m)'),
                                (4.75, 1.40, .025)):
        for section in sections:
            ax.axvspan(float(section['enter_x_m']), float(section['leave_x_m']), color='#d1583b', alpha=.12)
        for boundary in (-14., 14.):
            ax.axvline(boundary, color='.5', linestyle='-.', linewidth=.8)
        ax.axhline(threshold, color='.5', linestyle=':', linewidth=.8)
        ax.set_ylabel(y)
        ax.grid(alpha=.18)
    axes[0].legend(loc='upper right')
    axes[-1].set_xlabel('Measured net center x (m)')
    axes[-1].set_ylim(0, 1.25)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    runs, narrow, traces = [], [], {}
    for path in sorted(args.root.glob('*/*/summary.json')):
        run = path.parent
        for row in csv_rows(run/'episodes.csv'):
            trace = run/row['map_seed']/'trace.csv'
            if not trace.is_file():
                continue
            summary, sections, values = measure(run, row)
            runs.append(summary)
            narrow.extend(sections)
            traces[summary['stage'], summary['case']] = values
    write_csv(args.root/'speed_summary.csv', runs)
    write_csv(args.root/'narrow_sections.csv', narrow)
    (args.root/'speed_summary.json').write_text(json.dumps(runs, indent=2, allow_nan=False)+'\n')
    for level in ('low', 'medium', 'high'):
        for stage in ('refinement', 'extended', 'extended-refinement', 'extended-medium-lee',
                      'extended-conservative-interior'):
            if (stage, level) in traces and ('baseline', level) in traces:
                sections = [r for r in narrow if r['stage'] == stage and r['case'] == level]
                label = 'Original bounds, adjusted timing' if stage == 'refinement' else 'Extended inlet and outlet'
                plot_pair(traces['baseline', level], traces[stage, level], sections, label,
                          args.root/f'{level}-{stage}.png')


if __name__ == '__main__':
    main()
