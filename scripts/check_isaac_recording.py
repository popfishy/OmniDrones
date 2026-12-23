"""Verify a complete live-camera recording against its simulation metadata."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


def verify(path, *, decode=False):
    record = json.loads(path.with_suffix('.isaac.json').read_text())
    rendered = record['rendered_steps']
    result = record['episode']
    if (record['capture'] != 'live Isaac Sim RTX camera and PhysX rerun'
            or rendered[0] != 0 or rendered[-1] != record['terminal_step']
            or result['episode_len'] != rendered[-1]
            or any(not 0 < following - previous <= 4 for previous, following in zip(rendered, rendered[1:]))
            or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']):
        raise ValueError(f'Incomplete recording or invalid metadata: {path}')
    original = record['original']
    source = Path(record['source'])
    with (source / 'episodes.jsonl').open() as episodes:
        if not any(json.loads(line) == original for line in episodes):
            raise ValueError(f'Archived episode does not match recording metadata: {path}')
    stream, = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,nb_frames,duration', '-of', 'json', path,
    ]))['streams']
    frames = len(rendered) - 1 + record['initial_hold_frames'] + record['final_hold_frames']
    if ([stream['width'], stream['height']] != record['resolution'] or int(stream['nb_frames']) != frames
            or abs(float(stream['duration']) - frames / record['fps']) > 1 / record['fps']):
        raise ValueError(f'Encoded frames do not match the simulation timeline: {path}')
    if decode:
        subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', path, '-f', 'null', '-'], check=True)
    command = ['bash', 'scripts/record_crazyflie_isaac.sh', record['source'], str(original['slot']), str(path)]
    if record.get('preserve_origin'):
        command.append('--preserve-origin')
    return dict(path=str(path), source=record['source'], slot=original['slot'], scene=original['scene'],
                method=original['method'], dt_ms=round(record['physics_dt'] * 1000, 6),
                success=result['high_speed_complete'], penetrated=result['penetrated'],
                floor=result['target_floor'], differences=record['differences'], frames=frames,
                terminal_step=record['terminal_step'], sha256=record['sha256'],
                command=shlex.join(command))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', nargs='+', type=Path)
    args = parser.parse_args()
    print(json.dumps([verify(path, decode=True) for path in args.video], indent=2))
