"""Summarize matched vertical tracking runs and plot the recorded flight telemetry."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean


METRICS = (
    'actual_climb_m_s', 'actual_descent_m_s', 'climb_s', 'descent_s', 'flight_path_angle_deg',
    'height_rmse_m', 'height_peak_m', 'vertical_speed_rmse_m_s', 'vertical_speed_peak_m_s',
    'vertical_accel_peak_m_s2', 'fore_aft_gap_peak_m', 'left_right_gap_peak_m', 'net_pitch_peak_deg',
    'actual_roll_min_deg', 'actual_roll_max_deg', 'pitch_rmse_deg', 'roll_rmse_deg', 'plane_sag_mean_m',
    'plane_sag_peak_m', 'minimum_projected_area_m2', 'coupling_saturation_ratio', 'peak_rotor_fraction',
    'flight_attachment_max_m', 'gate_1_clearance_m', 'gate_2_clearance_m', 'spacing_min_m',
    'recovery_s', 'recovery_distance_m', 'tilt_onset_delay_s', 'assembly_ceiling_peak_m',
)


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def report(root):
    summary = []
    matched = common_criteria = None
    references = {}
    for path in sorted((root / 'holdout').glob('*/*/*/holdout.json')):
        label, payload, method = path.parent.relative_to(root / 'holdout').parts
        rows = read(path.with_suffix('.csv'))
        meta = json.loads(path.read_text())
        plan = json.loads(path.with_name('trajectory.json').read_text())
        layout_and_starts = [(row['seed'], row['start_x_m'], row['start_y_m']) for row in rows]
        if matched is None:
            matched = layout_and_starts
        if len(rows) != 20 or matched != layout_and_starts:
            raise ValueError(f'Expected the same 20 holdout starts in {path}')
        if plan['key_states'] != references.setdefault(label, plan['key_states']):
            raise ValueError(f'Translation reference changed within profile {label}')
        criteria = meta.get('vertical_assessment')
        if common_criteria is None:
            common_criteria = criteria
        if criteria != common_criteria:
            raise ValueError(f'Vertical criteria changed in {path}')
        windows = (plan['climb_window_s'], plan['descent_window_s'], plan['maneuver_time_s'], meta['assessment'])
        if windows != references.setdefault((label, 'windows'), windows):
            raise ValueError(f'Acceptance windows changed within profile {label}')
        complete = sum(int(float(row['complete_success'])) for row in rows)
        if complete != meta['complete_successes']:
            raise ValueError(f'Summary and records disagree in {path}')
        physical = [row for row in rows if int(row['physics_steps']) > 1]
        if len(physical) != len(rows):
            raise ValueError(f'Invalid initialization in {path}')
        samples = {key: [float(row[key]) for row in physical] for key in METRICS if key in rows[0]}
        means = {key: mean(values) for key, values in samples.items()}
        ranges = {key: [min(values), max(values)] for key, values in samples.items()}
        worst = max(float(row['flight_attachment_max_m']) for row in physical)
        failure_times = [int(float(row['first_failure_step'])) * meta['telemetry_period_s']
                         for row in rows if row['first_failure_reason']]
        summary.append(dict(profile=label, payload=payload, method=method, complete=complete,
                            passed_gates=meta['counts']['full_pass'], first_failures=Counter(
                                row['first_failure_reason'] for row in rows if row['first_failure_reason']),
                            first_failure_time_range_s=[min(failure_times), max(failure_times)] if failure_times else None,
                            ranges=ranges,
                            mean=means, worst_attachment_m=worst,
                            reference_climb_m_s=plan['peak_climb_m_s'],
                            reference_descent_m_s=plan['peak_descent_m_s'],
                            reference_path=str(path.with_name('trajectory.json').relative_to(root)),
                            episode_path=str(path.with_suffix('.csv').relative_to(root)),
                            checkpoint_sha256=meta['checkpoint_sha256']))
    (root / 'comparison.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def measure_trace(path):
    rows = read(path)
    vertical = 'filtered_vz_m_s' in rows[0]
    plan = json.loads(path.with_name('trajectory.json').read_text())
    if not vertical:
        # Reconstruct the same EMA from the archived raw 3-D velocity.
        summary = json.loads(path.with_name(path.name.removesuffix('_trace.csv') + '.json').read_text())
        alpha = -math.expm1(-summary['telemetry_period_s'] / summary['velocity_filter_time_constant_s'])
        filtered = [float(rows[0][f'v_{axis}_m_s']) for axis in 'xyz']
        for row in rows:
            filtered = [prior + alpha * (float(row[f'v_{axis}_m_s']) - prior)
                        for axis, prior in zip('xyz', filtered)]
            row['filtered_vz_m_s'] = filtered[2]
            row['flight_path_angle_deg'] = math.degrees(math.atan2(filtered[2], math.hypot(*filtered[:2])))
    start, stop = plan['maneuver_time_s']
    segment = [row for row in rows if start <= float(row['time_s']) <= stop]
    vz = 'filtered_vz_m_s'
    peak = max(segment, key=lambda row: float(row[vz]))
    angle = float(peak['flight_path_angle_deg'])
    reversal = next((float(last['time_s']) for first, last in zip(segment, segment[1:])
                     if float(first['v_ref_z_m_s']) > 1e-8 >= float(last['v_ref_z_m_s'])), None)
    around_reversal = [row for row in segment if reversal is not None
                       and abs(float(row['time_s']) - reversal) <= 0.50]
    result = dict(peak_climb_m_s=max(0.0, float(peak[vz])), flight_path_angle_at_peak_climb_deg=angle,
                  peak_descent_m_s=max(0.0, -min(float(row[vz]) for row in segment)),
                  reversal_time_s=reversal, velocity_signal=vz)
    if around_reversal:
        result.update(
            reversal_peak_height_error_m=max(abs(float(row['p_z_m']) - float(row['p_ref_z_m'])) for row in around_reversal),
            reversal_peak_attachment_m=max(float(row['attachment_m']) for row in around_reversal),
            reversal_net_pitch_range_deg=max(float(row['net_pitch_deg']) for row in around_reversal)
            - min(float(row['net_pitch_deg']) for row in around_reversal),
            reversal_peak_vertical_accel_m_s2=max(abs(float(row['a_filtered_z_m_s2'])) for row in around_reversal),
        )
    if vertical:
        result['net_sag_peak_m'] = max(abs(float(row['plane_sag_m'])) for row in segment)
        result['projected_area_min_m2'] = min(float(row['projected_area_m2']) for row in segment)
        if 'inverted_triangle_fraction' in rows[0]:
            result['max_inverted_triangle_fraction'] = max(float(row['inverted_triangle_fraction']) for row in segment)
        if plan['generator']['roll_deg'] and plan['generator']['pitch_deg']:
            result['joint_climb_and_pose_s'] = joint_climb_duration(path, plan, segment)
    return result


def joint_climb_duration(trace_path, plan, rows):
    summary = json.loads(trace_path.with_name(trace_path.name.removesuffix('_trace.csv') + '.json').read_text())
    criteria = summary['vertical_assessment']
    cfg = plan['generator']
    climb_begin, climb_end = plan['climb_window_s']
    consecutive = longest = 0
    for row in rows:
        climbing = (climb_begin <= float(row['time_s']) <= climb_end
                    and float(row['filtered_vz_m_s']) >= cfg['climb_m_s'] * criteria['speed_fraction'])
        follows = []
        for name, gap in (('pitch', 'fore_aft'), ('roll', 'left_right')):
            angle_ref = float(row[f'{name}_ref_deg'])
            angle_actual = float(row[f'net_{name}_deg'])
            gap_ref = float(row[f'{gap}_ref_m'])
            gap_actual = float(row[f'{gap}_gap_m'])
            follows.append(abs(angle_ref) >= abs(cfg[f'{name}_deg']) * 0.72
                           and angle_actual * math.copysign(1, angle_ref) >= abs(angle_ref) * criteria[f'{name}_min_fraction']
                           and gap_actual * math.copysign(1, gap_ref) >= abs(gap_ref) * criteria['height_difference_min_fraction'])
        consecutive = consecutive + 1 if climbing and all(follows) else 0
        longest = max(longest, consecutive)
    return longest * summary['telemetry_period_s']


def plot(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = read(path)
    time = [float(row['time_s']) for row in rows]
    plan = json.loads(path.with_name('trajectory.json').read_text())
    episode = read(path.with_name(path.name.removesuffix('_trace.csv') + '.csv'))[0]
    failure_step = int(float(episode['first_failure_step']))
    failure = next((float(row['time_s']) for row in rows if int(row['step']) == failure_step), None)
    fig, panels = plt.subplots(5, 1, figsize=(9, 11), sharex=True, layout='constrained')
    values = (
        ('Height (m)', ['p_z_m', 'p_ref_z_m', *(f'drone_z_m_{i}' for i in range(1, 5))]),
        ('Vertical speed (m/s)', ['filtered_vz_m_s', 'v_ref_z_m_s']),
        ('Vertical accel. (m/s²)', ['a_filtered_z_m_s2', 'a_ref_z_m_s2']),
        ('Net attitude (deg)', ['net_pitch_deg', 'pitch_ref_deg', 'net_roll_deg', 'roll_ref_deg']),
        ('Deformation (m)', ['plane_sag_m', 'attachment_m']),
    )
    for axis, (label, columns) in zip(panels, values):
        for key in columns:
            axis.plot(time, [float(row[key]) for row in rows], '--' if 'ref' in key else '-', label=key)
        axis.set_ylabel(label)
        axis.grid(alpha=.25)
        axis.legend(ncol=3, fontsize=8)
        for window, color in ((plan['climb_window_s'], '#cdede7'), (plan['descent_window_s'], '#dbe8fc')):
            if window and window[0] < time[-1]:
                axis.axvspan(window[0], min(window[1], time[-1]), color=color, alpha=0.50, zorder=0)
        if failure_step and failure is not None:
            axis.axvline(failure, color='#ae3e44', linestyle=':', linewidth=1.2)
    if episode['first_failure_reason'] and failure is not None:
        panels[0].set_title(f"{episode['first_failure_reason'].replace('_', ' ')} at {failure:.2f} s", loc='left')
    panels[-1].set_xlabel('Time (s)')
    fig.savefig(path.with_suffix('.png'), dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--baseline', type=Path, help='archived L3/L4 maneuver results')
    args = parser.parse_args()
    summary = report(args.output)
    traces = {}
    for folder in ('dev', 'video'):
        for path in sorted((args.output / folder).rglob('*_trace.csv')):
            if not path.with_name('trajectory.json').exists():
                continue
            if folder == 'video':
                plot(path)
            traces[str(path.relative_to(args.output))] = measure_trace(path)
    (args.output / 'trace_metrics.json').write_text(json.dumps(traces, indent=2) + '\n')
    if args.baseline:
        baseline = {}
        for kind in ('reversals', 'dive_recovery', 'helix', 'figure_eight'):
            for path in sorted((args.baseline / 'video').glob(f'*/{kind}/zero/*_trace.csv')):
                baseline[str(path.relative_to(args.baseline))] = measure_trace(path)
        (args.output / 'l3_l4_reference.json').write_text(json.dumps(baseline, indent=2) + '\n')
    print(f'{len(summary)} matching holdout groups, {20 * len(summary)} trials')


if __name__ == '__main__':
    main()
