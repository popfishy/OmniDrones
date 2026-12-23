"""Build paired transport comparisons from complete same-scene batches."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median, quantiles

from research.common.results import interval


def load(path):
    metadata = json.loads(path.with_suffix('.json').read_text())
    with path.open() as stream:
        samples = list(csv.DictReader(stream))
    cases = {int(row['scene']): row for row in samples}
    expected = set(range(metadata['base'], metadata['base'] + metadata['count']))
    if set(cases) != expected or len(cases) != len(samples):
        raise ValueError(f'Incomplete assignments in {path}')
    if sum(int(row['transport_pass']) for row in samples) != metadata['passed']:
        raise ValueError(f'Scores disagree in {path}')
    for row in samples:
        if int(row['transport_pass']) and (float(row['peak_attachment_m']) > .12 or float(row['peak_depth_m']) > .045
                                          or float(row.get('mesh_peak_m', 0.)) > .40 or float(row.get('fail_attitude', 0.))):
            raise ValueError(f'Passing scene {row["scene"]} exceeds a transport safety limit')
    return metadata, cases


def pairs(first, second):
    left_meta, left = first
    right_meta, right = second
    fields = ('phase', 'level', 'base', 'count', 'load_reference_offset_m', 'windows')
    route_defaults = dict(arena='legacy', compact=0., ramp_time=0., transition=.24, entry_hold=.35, plateau=.56,
                          speed_margin=1., tilt=0., unload_gain=3., brake=.08, route_brake_timing=False)
    if (any(left_meta.get(key) != right_meta.get(key) for key in fields) or left.keys() != right.keys()
            or any(left_meta.get(key, default) != right_meta.get(key, default) for key, default in route_defaults.items())):
        raise ValueError('Runs use different assignments, arena, or reference')
    scene_fields = ('shape', 'mass', 'target', 'dimensions', 'rpy', 'mirror', 'reference_peak')
    for key in left:
        if any(left[key].get(field) != right[key].get(field) for field in scene_fields):
            raise ValueError(f'Scene {key} differs between the runs')
    left_win = {key for key, row in left.items() if int(row['transport_pass'])}
    right_win = {key for key, row in right.items() if int(row['transport_pass'])}
    print(f'共同 {len(left_win & right_win)}/{len(left)}，首组独有 {len(left_win - right_win)}，次组独有 {len(right_win - left_win)}')


def summarize(batch):
    meta, rows = batch
    passed = [row for row in rows.values() if int(row['transport_pass'])]
    total = Counter(row['shape'] for row in rows.values())
    by_shape = Counter(row['shape'] for row in passed)
    prefix = [float(row['payload_rmse_m']) for row in rows.values() if int(row['measured_steps'])]
    errors = [float(row['payload_rmse_m']) for row in passed if int(row['measured_steps'])]
    failures = Counter(field[5:] for row in rows.values() for field in row
                       if field.startswith('fail_') and float(row[field]))
    print(meta['phase'], meta['method'], f"{meta['ms']} ms", interval(len(passed), len(rows)),
          {shape: f'{by_shape[shape]}/{count}' for shape, count in total.items()})
    print('RMSE (m)', dict(complete_median=median(errors) if errors else None,
                          complete_p90=quantiles(errors, n=10, method='inclusive')[8] if len(errors) > 1 else None,
                          prefix_median=median(prefix) if prefix else None))
    print('安全失败', dict(failures))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path, nargs='?')
    args = parser.parse_args()
    first = load(args.first)
    summarize(first)
    if args.second:
        second = load(args.second)
        summarize(second)
        pairs(first, second)
