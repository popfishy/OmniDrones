"""Shared video checks, outcome labels and paired-study statistics."""

import json
from math import sqrt
import subprocess


def verify(path, ticks, score_step, horizon=1850):
    assert ticks[0] == 0 and score_step in ticks and ticks[-1] == horizon
    assert all(0 < after - before <= 4 for before, after in zip(ticks, ticks[1:]))
    probe = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
        '-show_entries', 'stream=width,height,nb_read_frames,duration', '-of', 'json', str(path)])
    stream, = json.loads(probe)['streams']
    assert int(stream['nb_read_frames']) == len(ticks) and abs(float(stream['duration']) - horizon * .008) < .096
    assert [stream['width'], stream['height']] == [1920, 1080]
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(path), '-f', 'null', '-'], check=True)
    return stream


def outcome(record):
    if 'transport_pass' in record:
        if int(record['transport_pass']):
            return 'transport complete'
        if not int(record['settled']) and float(record['stage_success']):
            return 'late pickup'
        if int(record['lost']):
            return 'support interrupted'
        return ', '.join(key[5:] for key in record if key.startswith('fail_') and float(record[key])) or 'timeout'
    if float(record['depth_stop_s']):
        return 'depth stop'
    if int(record['passed']):
        return 'complete'
    if float(record['stage_success']):
        return 'complete but below speed'
    return ', '.join(key[5:] for key in record if key.startswith('fail_') and float(record[key])) or 'timeout'


def interval(wins, count):
    quantile = 1.95996398454
    rate = wins / count
    center = rate + quantile**2 / (2 * count)
    radius = quantile * sqrt((rate * (1 - rate) + quantile**2 / (4 * count)) / count)
    scale = 100 / (1 + quantile**2 / count)
    return f'{wins}/{count} ({(center-radius)*scale:.1f}–{(center+radius)*scale:.1f}%)'
