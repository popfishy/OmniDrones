"""Verify timing, complete step coverage and decoded size of native flight recordings."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess


def check(run):
    summary = json.loads((run/'summary.json').read_text())
    video = summary.get('video')
    if video is None:
        video = json.loads((run/'video.json').read_text())
    dt = summary.get('dt_s', video.get('simulation_dt_s'))
    first_hold = video.get('initial_hold_frames', video.get('first_hold_frames'))
    last_hold = video.get('final_hold_frames', video.get('last_hold_frames'))
    terminal = video['terminal_step']
    trace = next(iter(run.glob('**/trace.csv')))
    with trace.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    steps = video['rendered_steps']
    if (steps[0] != 0 or steps[-1] != terminal or len(rows) != terminal+1
            or int(rows[-1]['step']) != terminal):
        raise ValueError(f'{run} does not cover step 0 through terminal step {terminal}')
    stride = video.get('stride_steps', 2)
    expected_steps = list(range(0, terminal+1, stride))
    if expected_steps[-1] != terminal:
        expected_steps.append(terminal)
    if steps != expected_steps or video['playback_speed'] != 1.:
        raise ValueError(f'{run} does not use 1× playback with stride {stride}')
    if abs(float(rows[-1]['time_s']) - terminal*dt) > 1e-6:
        raise ValueError(f'{run} terminal time does not match telemetry')
    clip = str(run/'episode.mp4')
    result = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                                      '-show_entries', 'stream=width,height,r_frame_rate,nb_read_frames,duration',
                                      '-of', 'json', clip], text=True)
    stream = json.loads(result)['streams'][0]
    expected_frames = first_hold + len(steps) - 1 + last_hold
    numerator, denominator = map(int, stream['r_frame_rate'].split('/'))
    fps = numerator / denominator
    if ([stream['width'], stream['height']] != [1920, 1080] or
            int(stream['nb_read_frames']) != expected_frames or not math.isclose(fps, 1/(stride*dt), rel_tol=1e-4)):
        raise ValueError(f'Unexpected decoded dimensions, frame count or fps for {run}: {stream}')
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', clip, '-an', '-f', 'null', '-'], check=True)
    rotor_fields = [key for key in rows[0] if key.endswith('_rad_s')]
    if not rotor_fields or not all(max(abs(float(r[key])) for r in rows) > 0 for key in rotor_fields):
        raise ValueError(f'Missing per-motor rotor animation input: {run}')
    return dict(case=f'{run.parent.name}/{run.name}', width=stream['width'], height=stream['height'], fps=fps,
                frames=expected_frames, duration_s=float(stream['duration']), first_step=0,
                terminal_step=terminal, terminal_time_s=terminal*dt, stride_steps=stride,
                first_hold_frames=first_hold, final_hold_frames=last_hold, rotor_count=len(rotor_fields))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('runs', type=Path, nargs='+')
    args = parser.parse_args()
    reports = [check(run) for run in args.runs]
    args.output.write_text(json.dumps(reports, indent=2)+'\n')


if __name__ == '__main__':
    main()
