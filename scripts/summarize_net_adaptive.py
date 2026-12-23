"""Check matched scene denominators and print Markdown for one paired evaluation."""

import argparse
from collections import Counter
import csv
import json
from math import sqrt
from pathlib import Path


def interval(wins, count):
    quantile = 1.95996398454
    rate = wins / count
    center = rate + quantile**2 / (2 * count)
    radius = quantile * sqrt((rate * (1 - rate) + quantile**2 / (4 * count)) / count)
    scale = 100 / (1 + quantile**2 / count)
    return f'{wins}/{count} ({(center-radius)*scale:.1f}–{(center+radius)*scale:.1f}%)'


def read(path):
    info = json.loads(path.with_suffix('.json').read_text())
    with path.open() as stream:
        records = list(csv.DictReader(stream))
    if 'physics_ms' in info and 'variants' in info:
        info.update(phase='preshape', ms=info['physics_ms'], comparison=[f'v{index}' for index in range(len(info['variants']))])
    transport = info['phase'] == 'validation'
    if not transport and info['phase'] not in ('dev', 'test', 'preshape'):
        raise ValueError('Expected transport validation, dev or test')
    if transport:
        groups, base = {4: 60}, info['base']
    elif info['phase'] == 'preshape':
        groups, base = {5: info['count']}, info['base']
    elif info['phase'] == 'dev':
        groups, base = {5: 36, 0: 9, -1: 9}, 3650000
    else:
        groups, base = {1: 24, 2: 24, 3: 24, 4: 24, 5: 60, 0: 20, -1: 16}, 3800000
    variants = info.get('comparison') or [info.get('method', 'policy')]
    expected = {}
    for stage, size in groups.items():
        for index in range(size):
            shape = ('cube', 'box', 'sphere')[index % 3] if stage in (4, 5) else 'cube'
            expected[base + len(expected)] = (stage, shape)
    mapped = {}
    for row in records:
        scene = int(row['scene'])
        key = (int(row.get('variant', 0)), scene)
        if key in mapped or key[0] not in range(len(variants)) or expected.get(scene) != (int(row['stage']), row['shape']):
            raise ValueError(f'Duplicate or unexpected assignment: {key}')
        complete = bool(float(row['stage_success']))
        if complete and (float(row['support_s']) < .5 or float(row['transport_m']) < 1 or float(row['recovery_s']) < .25
                         or float(row['failure']) or float(row['peak_attachment_m']) > .12 or float(row['peak_depth_m']) > .045):
            raise ValueError(f'Invalid success at {key}')
        expected_pass = complete and (bool(int(row['settled'])) and not int(row['lost']) if transport else
                                      int(row['stage']) == -1 or float(row['contact_speed_m_s']) > 4.5)
        if int(row['transport_pass' if transport else 'passed']) != expected_pass:
            raise ValueError(f'Score mismatch at {key}')
        row['won'] = expected_pass
        mapped[key] = row
    if len(mapped) != len(expected) * len(variants):
        raise ValueError('Incomplete denominator')
    return info, variants, mapped


def compare(two, one):
    meta, variants, left = read(two)
    other, matching, right = read(one)
    fields = ('phase', 'base', 'method', 'lift', 'bias', 'gentle', 'gain', 'weight', 'settings', 'smooth_z', 'variants',
              'plain', 'zero', 'added_before', 'resume')
    if (meta['ms'], other['ms']) != (2, 1) or variants != matching or left.keys() != right.keys() or any(
            meta.get(field) != other.get(field) for field in fields):
        raise ValueError('Different policies, steps or allocations')
    groups = {}
    for key, row in sorted(left.items()):
        if any(row[field] != right[key][field] for field in ('shape', 'mass', 'dimensions', 'rpy', 'offset', 'dz', 'heights', 'target')):
            raise ValueError(f'Scene mismatch at {key}')
        group = '运输' if meta['phase'] == 'validation' else 'S' + row['stage']
        for label in ([group, group + '/' + row['shape']] if group in ('运输', 'S5') else [group]):
            groups.setdefault((variants[key[0]], label), []).append(key)
    print('|方法|场景|2 ms (95% Wilson)|1 ms (95% Wilson)|共同|仅 2 / 仅 1|')
    print('|---|---|---|---|---|---|')
    for (variant, label), keys in groups.items():
        wins = [sum(data[key]['won'] for key in keys) for data in (left, right)]
        common = sum(left[key]['won'] and right[key]['won'] for key in keys)
        print(f'|{variant}|{label}|{interval(wins[0],len(keys))}|{interval(wins[1],len(keys))}|{common}/{len(keys)}|{wins[0]-common} / {wins[1]-common}|')
    for step, data in [(2, left), (1, right)]:
        for index, name in enumerate(variants):
            selected = [row for (variant, scene), row in data.items() if variant == index and
                        (meta['phase'] == 'validation' or row['stage'] == '5')]
            failures = Counter(field[5:] for row in selected for field in row if field.startswith('fail_') and float(row[field]))
            print(name, step, 'ms', '接触/达速/完整/计分', *(sum(float(row[key]) > limit for row in selected)
                    for key, limit in [('contact', 0), ('contact_speed_m_s', 4.5), ('stage_success', 0), ('won', 0)]), dict(failures))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('two_ms', type=Path)
    parser.add_argument('one_ms', type=Path)
    args = parser.parse_args()
    compare(args.two_ms, args.one_ms)
