"""Decode and verify native camera recordings."""

import json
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
