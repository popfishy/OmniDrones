"""Aggregate matched maneuver trials and plot telemetry from recorded rollouts."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np
import yaml

matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def plot(path):
    rows = read_csv(path)
    time = [float(row['time_s']) for row in rows]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout='constrained')
    for axis, label, fields in zip(axes, ('Position (m)', 'Speed (m/s)', 'Net attitude (deg)'), (
        [('p_z_m', 'Height'), ('p_ref_z_m', 'Height reference'), ('p_y_m', 'Lateral'), ('p_ref_y_m', 'Lateral reference')],
        [('net_speed_m_s', 'Measured speed')],
        [('net_roll_deg', 'Measured roll'), ('roll_ref_deg', 'Roll reference'), ('net_pitch_deg', 'Measured pitch'), ('pitch_ref_deg', 'Pitch reference')],
    )):
        for field, legend in fields:
            axis.plot(time, [float(row[field]) for row in rows], '--' if 'reference' in legend else '-', label=legend)
        axis.set_ylabel(label)
        axis.grid(alpha=.25)
    velocity = np.array([[float(row[f'v_ref_{axis}_m_s']) for axis in 'xyz'] for row in rows])
    axes[1].plot(time, np.linalg.norm(velocity, axis=1), '--', label='Speed reference')
    axes[1].plot(time, [float(row['velocity_error_m_s']) for row in rows], label='Velocity error norm', alpha=.55)
    for axis in axes:
        axis.legend(loc='best', ncol=2, fontsize=8)
    axes[-1].set_xlabel('Simulation time (s)')
    fig.savefig(path.with_suffix('.png'), dpi=150)
    plt.close(fig)


def summarize(root, presets):
    results = []
    matched = None
    cases = [(kind, preset, payload, method)
             for kind, preset in presets.items() for payload in ('empty', 'loaded')
             for method in ('zero', 'old', 'new')]
    cases += [(kind + '_reduced', presets[kind], 'loaded', 'zero')
              for kind in ('reversals', 'figure_eight')]
    cases.append(('figure_eight_gentle', presets['figure_eight'], 'loaded', 'zero'))
    references = {}
    for kind, preset, payload, method in cases:
        run = root / 'holdout' / payload / kind / method
        path = run / 'holdout.csv'
        if not path.is_file() or not (run / 'holdout.json').is_file():
            continue
        rows = read_csv(path)
        meta = json.loads((run / 'holdout.json').read_text())
        plan = json.loads((run / 'trajectory.json').read_text())
        starts = [(r['seed'], r['start_x_m'], r['start_y_m']) for r in rows]
        if matched is None:
            matched = starts
        if matched != starts or len(rows) != 20:
            raise ValueError(f'Unmatched starts or fewer than 20 trials in {run}')
        reference = (plan['waypoints_time_and_position'], plan['speed_knot_m_s'], meta['assessment'])
        if references.setdefault(kind, reference) != reference:
            raise ValueError(f'Reference or frozen criteria differ in {run}')
        completed = sum(float(row['complete_success']) == 1 for row in rows)
        if completed != meta['complete_successes']:
            raise ValueError(f'CSV success counts differ from summary in {run}')
        clean = [row for row in rows if int(row['passed_gates']) == 2]
        metrics = {}
        for key in ('actual_peak_speed_m_s', 'actual_height_change_m', 'position_rmse_m', 'position_peak_m',
                    'velocity_rmse_m_s', 'velocity_peak_m_s', 'lateral_peak_m', 'actual_curvature_p95_m_inv',
                    'actual_peak_tilt_deg', 'actual_roll_min_deg', 'actual_roll_max_deg', 'recovery_s', 'bank_follow_fraction',
                    'actual_climb_m_s', 'actual_descent_m_s', 'peak_rotor_fraction'):
            values = [float(row[key]) for row in clean]
            metrics[f'mean_{key}'] = mean(values) if values else None
        for key in ('gate_1_clearance_m', 'gate_2_clearance_m', 'spacing_min_m', 'left_spacing_min_m', 'right_spacing_min_m'):
            metrics[f'min_{key}'] = min((float(row[key]) for row in clean), default=None)
        metrics['max_attachment_m'] = max((float(row['flight_attachment_max_m']) for row in clean), default=None)
        results.append(dict(kind=kind, level=preset['level'], payload=payload, method=method,
                            turns_completed=len(clean), accepted=completed, passes=completed >= 18,
                            reference_peak_speed_m_s=plan['peak_speed_m_s'], reference_min_radius_m=plan['min_radius_m'],
                            reference_total_seconds=plan['total_seconds'], reference_height_range_m=plan['height_range_m'],
                            first_failures=dict(Counter(row['first_failure_reason'] for row in rows if row['first_failure_reason'])),
                            checkpoint_sha256=meta['checkpoint_sha256'], **metrics))
    return results


def write_video_index(root, presets, results):
    lines = ['# 轨迹与视频', '',
             '峰值速度和高度变化来自对应录像的实测轨迹。留出计数采用相同 20 个起点，表中按零残差、原 MAPPO、新 MAPPO 排列。', '',
             '| 等级 | 轨迹 | 工况 | 峰值速度 (m/s) | 高度变化 (m) | 峰值倾角 (°) | 留出完整通过 | 回放 |',
             '| --- | --- | --- | ---: | ---: | ---: | --- | --- |']
    by_case = {(row['kind'], row['payload'], row['method']): row['accepted'] for row in results}
    for preset in presets:
        for kind in (preset, preset + '_reduced', preset + '_gentle', preset + '_stress'):
            for payload in ('empty', 'loaded'):
                folder = root / 'video' / payload / kind / 'zero'
                for trace in sorted(folder.glob('video_*.csv')):
                    if trace.stem.endswith('_trace') or not (folder / (trace.stem + '.json')).exists():
                        continue
                    row = read_csv(trace)[0]
                    video = folder / f"episode_{row['seed']}.mp4"
                    if not video.is_file():
                        continue
                    status = '通过' if float(row['complete_success']) else '超限或失稳'
                    outcomes = ' / '.join(str(by_case.get((kind, payload, method), '—')) for method in ('zero', 'old', 'new'))
                    link = video.relative_to(root).as_posix()
                    label = '空网' if payload == 'empty' else '40 g'
                    speed, height, tilt = (float(row[k]) for k in ('actual_peak_speed_m_s', 'actual_height_change_m', 'actual_peak_tilt_deg'))
                    lines.append(f"| L{presets[preset]['level']} | `{kind}` | {label} | {speed:.2f} | {height:.2f} | {tilt:.1f} | {outcomes} | [{status}]({link}) |")
    (root / 'videos.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.output
    presets = yaml.safe_load((ROOT / 'cfg/task/NetGateTrajectoryManeuverLevels.yaml').read_text())
    results = summarize(root, presets)
    if results:
        (root / 'comparison.json').write_text(json.dumps(results, indent=2) + '\n')
    write_video_index(root, presets, results)
    for trace in (root / 'video').rglob('*_trace.csv'):
        if not trace.with_suffix('.png').exists():
            plot(trace)
    base = sum(row['kind'] in presets for row in results)
    print(f'{base}/48 standard evaluations and {len(results) - base} reduced-load evaluations summarized')


if __name__ == '__main__':
    main()
