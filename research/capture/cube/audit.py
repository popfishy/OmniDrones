"""Audit paired physics and score frozen cube trials without using holdout for selection."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from research.capture.cube.study import ROOT, SOURCES, digest, read, write


def episodes(folder, expected_cases=None):
    meta = read(folder / 'finished.json')
    assigned = read(folder / 'assignments.json')
    rows = sorted(map(json.loads, (folder / 'episodes.jsonl').read_text().splitlines()), key=lambda row: row['slot'])
    assert len(rows) == len(assigned) == meta['episodes']
    assert [row['slot'] for row in rows] == list(range(len(assigned)))
    for row, item in zip(rows, assigned):
        assert all(row[key] == value for key, value in item.items())
        assert bool(row['high_speed_complete']) == bool(row['stage_success'] and row['contact_speed_m_s'] > 4.5)
        if row['stage_success']:
            assert row['support_s'] >= .5 and row['transport_m'] >= 1. and row['recovery_s'] >= .25
            assert row['terminal_error_m'] <= .30 and row['net_tilt_deg'] <= 12.
            assert row['peak_attachment_m'] <= .12 and row['minimum_spacing_m'] >= .60
            assert not row['failure'] and not any(row[key] for key in row if key.startswith('fail_'))
    if expected_cases is not None:
        by_method = {(row['route'], row['method']) for row in rows}
        for route, method in by_method:
            group = [row for row in rows if (row['route'], row['method']) == (route, method)]
            assert len(group) == len(expected_cases)
            actual = {row['scene']: {key: row[key] for key in ('scene', 'group', 'offset', 'target')} for row in group}
            assert actual == {row['scene']: row for row in expected_cases}
    return rows


def physics(root, prefix, destination=None):
    protocol = read(root / 'protocol.json')
    gates = protocol['gates']
    report = {}
    traces = []
    for ms in (2, 1):
        folder = root / f'{prefix}-{ms}ms'
        assigned_scenes = {row['scene'] for row in read(folder / 'assignments.json')}
        splits = [split for split in ('development', 'validation') if assigned_scenes == {
            row['scene'] for row in protocol[split][:4]}]
        assert len(splits) == 1
        rows = episodes(folder, protocol[splits[0]][:4])
        fields = read(folder / 'physics-fields.json')
        checks = read(folder / 'independent-checks.json')
        assert len(fields['edges']) == 60 and fields['dt'] == ms / 1000
        assert checks['separate_reset'] and checks['max_hover_drift_m'] <= gates['hover_drift_m']
        assert checks['fall_error_m'] <= gates['fall_error_m']
        measures = []
        samples = []
        for row in rows:
            raw = np.load(folder / f'physics-{row["slot"]:03}.npy')
            assert len(raw) == round(row['episode_len'] * 8 / ms)
            assert np.isfinite(raw).all()
            assert raw.shape[1] == 379
            center, nodes, forces, torques, reaction = (raw[:, :3], raw[:, 18:126].reshape(-1, 36, 3), raw[:, 234:237],
                                                        raw[:, 237:240], raw[:, 240:348].reshape(-1, 36, 3))
            compensated = np.linalg.norm(raw[:, 349:352], axis=1) > .1
            first = np.flatnonzero(np.linalg.norm(forces, axis=1) >= .04)
            if len(first):
                event = first[0]
                assert compensated[:event].all() and not compensated[event:].any()
                assert math.isclose(row['first_contact_s'], (event + 1) * ms / 1000, abs_tol=2e-6)
            else:
                assert compensated.all()
            inspect = np.arange(0, min(4000 // ms + 1, len(raw)), 8 // ms)
            assert compensated[inspect].all()
            samples.append(nodes[inspect] - nodes[inspect].mean(1, keepdims=True))
            balance = np.linalg.norm(forces + reaction.sum(1), axis=1).max()
            moment = np.linalg.norm(torques + np.cross(nodes - center[:, None], reaction).sum(1), axis=1).max()
            depth = raw[:, 348].max()
            measures.append(dict(slot=row['slot'], method=row['method'], route=row['route'], scene=row['scene'],
                force_balance_n=float(balance), moment_balance_nm=float(moment), max_depth_m=float(depth),
                first_contact_s=row['first_contact_s'], speed_m_s=row['contact_speed_m_s'], success=row['stage_success']))
        traces.append(samples)
        report[ms] = dict(checks=checks, measures=measures, score=summarize(rows))
    empty_rms = []
    for first, second in zip(*traces):
        length = min(len(first), len(second))
        assert length == 501
        delta = first[:length] - second[:length]
        empty_rms.append(float(np.sqrt((delta**2).sum(2).mean(1)).max()))
    all_measures = [entry for step in report.values() for entry in step['measures']]
    limits = {key: max(row[key] for row in all_measures) for key in ('force_balance_n', 'moment_balance_nm', 'max_depth_m')}
    criteria = dict(force_balance=limits['force_balance_n'] <= gates['force_balance_n'],
                    moment_balance=limits['moment_balance_nm'] <= gates['moment_balance_nm'],
                    depth=limits['max_depth_m'] <= gates['maximum_depth_m'],
                    empty_net=max(empty_rms) <= gates['empty_shape_rms_m'])
    routes = read(root / f'{prefix}-2ms/routes.json')
    saved = read(root / f'{prefix}-2ms/sources.json')
    inputs = {name for name in SOURCES if name.startswith(('omni_drones/', 'cfg/')) or name == 'research/common/runtime.py'}
    if 'omni_drones/envs/transport/timed_trajectory.py' in saved:
        inputs = {name.replace('omni_drones/planning/', 'omni_drones/envs/transport/') for name in inputs}
    if 'scripts/net_runtime.py' in saved:
        inputs.remove('research/common/runtime.py')
        inputs.add('scripts/net_runtime.py')
    if 'omni_drones/envs/transport/net_gate.py' in saved:
        inputs.difference_update({'cfg/algo/mappo_net.yaml', 'cfg/net/bounded-course.json', 'research/common/runtime.py',
                                  'omni_drones/envs/net_capture/config.py', 'omni_drones/envs/transport/net_base.py',
                                  'omni_drones/envs/transport/net_trajectory.py'})
        inputs.update({'cfg/task/NetGate.yaml', 'omni_drones/envs/transport/net_gate.py',
                       'omni_drones/envs/transport/suspended_ball_trajectory.py'})
    paired = read(root / f'{prefix}-1ms/sources.json')
    assert saved.keys() == paired.keys()
    sources = {name: saved[name] for name in sorted(inputs)}
    assert all(paired[name] == checksum for name, checksum in sources.items())
    allowed_routes = [route for route in range(len(routes)) if all(
        row['max_depth_m'] <= gates['maximum_depth_m'] and row['force_balance_n'] <= gates['force_balance_n'] and
        row['moment_balance_nm'] <= gates['moment_balance_nm'] for row in all_measures if row['route'] == route)]
    config = read(root / f'{prefix}-2ms/routes.json')
    assert config == read(root / f'{prefix}-1ms/routes.json')
    captured_cfg = read_yaml_config(root / f'{prefix}-2ms/config.yaml')
    assert captured_cfg == read_yaml_config(root / f'{prefix}-1ms/config.yaml')
    result = dict(prefix=prefix, split=splits[0], train_allowed=all(criteria.values()), criteria=criteria, maxima=limits, sources=sources,
                  routes=routes, allowed_routes=allowed_routes, retain_entry_normal=captured_cfg,
                  empty_shape_peak_rms_m=empty_rms, steps=report)
    write(destination or root / 'physics-audit.json', result)
    print('PHYSICS', result['train_allowed'], criteria, limits, 'empty max', max(empty_rms),
          'routes with admissible contact depth', allowed_routes, flush=True)


def read_yaml_config(path):
    from omegaconf import OmegaConf

    return bool(OmegaConf.load(path).task.retain_entry_normal)


def summarize(rows):
    count = len(rows)
    high = sum(int(row['high_speed_complete']) for row in rows)
    metrics = Counter({key: sum(int(row[key]) for row in rows) for key in rows[0] if key.startswith('fail_')})
    for name in ('stage_success', 'high_speed_complete', 'contact', 'over_face', 'timeout', 'unstable'):
        metrics[name] = sum(int(row[name]) for row in rows)
    metrics.update(speed_pass=sum(row['contact_speed_m_s'] > 4.5 for row in rows),
                   support=sum(row['best_support_s'] >= .5 for row in rows),
                   transport=sum(row['best_transport_m'] >= 1. for row in rows),
                   recovery=sum(row['best_recovery_s'] >= .25 for row in rows))
    portion = high / count
    normal = 1.95996398454
    uncertainty = normal * math.sqrt(portion * (1 - portion) / count + normal**2 / (4 * count**2))
    denom = 1 + normal**2 / count
    midpoint = portion + normal**2 / (2 * count)
    return dict(n=count, **metrics, high_ci_95=[max(0., (midpoint - uncertainty) / denom), min(1., (midpoint + uncertainty) / denom)],
                median={key: float(np.median([row[key] for row in rows])) for key in
                        ('contact_speed_m_s', 'best_support_s', 'best_transport_m', 'best_recovery_s', 'peak_attachment_m')})


def development(folders):
    result = []
    for folder in folders:
        rows = episodes(folder)
        by_cell = {(row['route'], row['method']) for row in rows}
        cells = [dict(route=route, method=method, **summarize([
            row for row in rows if row['route'] == route and row['method'] == method])) for route, method in sorted(by_cell)]
        result.append(dict(folder=str(folder), cells=cells))
        for cell in cells:
            print(folder.name, *(f'{name}={cell[name]}' for name in ('route', 'method', 'n', 'stage_success',
                  'high_speed_complete', 'support', 'transport', 'recovery', 'unstable')), cell['median'])
    return result


def select(root, folders, method_map):
    protocol = read(root / 'protocol.json')
    assert not (root / 'frozen.json').exists()
    choices = {name: [] for name in method_map}
    routes = read(folders[0] / 'routes.json')
    retain_entry_normal = read_yaml_config(folders[0] / 'config.yaml')
    for folder in folders:
        assert read(folder / 'routes.json') == routes
        assert read_yaml_config(folder / 'config.yaml') == retain_entry_normal
        assert (folder / 'sources.json').is_file()
        rows = episodes(folder)
        weights = read(folder / 'weights.json')
        for method, pathname in weights.items():
            for category, prefix in method_map.items():
                if not method.startswith(prefix):
                    continue
                selected = [row for row in rows if row['method'] == method]
                high = [row for row in selected if row['route'] == len(routes) - 1]
                if not high:
                    continue
                assert {row['scene'] for row in high} == {row['scene'] for row in protocol['validation']}
                score = summarize(high)
                low = [row for row in selected if row['route'] == 0]
                rank = [score['high_speed_complete'], score['stage_success'], -score['unstable'], score['recovery'],
                        score['median']['best_support_s'], score['median']['best_transport_m'],
                        sum(row['stage_success'] for row in low)]
                choices[category].append(dict(method=method, path=pathname, sha256=digest(Path(pathname)),
                                              folder=str(folder), score=score, rank=rank))
    if not all(choices.values()):
        raise ValueError('Each learned method needs an independent development validation result')
    selected = {method: max(items, key=lambda row: row['rank']) for method, items in choices.items()}
    write(root / 'frozen.json', dict(protocol=digest(root / 'protocol.json'), routes=routes, weights=selected,
                retain_entry_normal=retain_entry_normal,
                candidates=choices, sources={name: digest(ROOT / name) for name in (*SOURCES, 'research/capture/cube/audit.py')}))
    for method, row in selected.items():
        print('SELECT', method, row['method'], row['rank'], flush=True)


def final(root):
    protocol = read(root / 'protocol.json')
    frozen = read(root / 'frozen.json')
    assert digest(root / 'protocol.json') == frozen['protocol']
    steps = {}
    for ms in (2, 1):
        folder = root / f'holdout-{ms}ms'
        assert read(folder / 'routes.json') == frozen['routes']
        assert read(folder / 'weights.json') == {name: row['path'] for name, row in frozen['weights'].items()}
        rows = episodes(folder, protocol['holdout'])
        assert len(rows) == 3 * len(protocol['holdout']) and {row['route'] for row in rows} == {len(frozen['routes']) - 1}
        steps[ms] = {name: {row['scene']: row for row in rows if row['method'] == name} for name in ('anti', *frozen['weights'])}
    output = {}
    for name in steps[2]:
        each = [steps[ms][name] for ms in (2, 1)]
        assert each[0].keys() == each[1].keys()
        result = [summarize(list(step.values())) for step in each]
        output[name] = dict(ms2=result[0], ms1=result[1], paired_success=sum(
            all(batch[scene]['high_speed_complete'] for batch in each) for scene in each[0]),
            meets_primary=all(batch['high_speed_complete'] >= protocol['held_out_goal'] for batch in result),
            meets_ideal=all(batch['high_speed_complete'] >= protocol['held_out_ideal'] for batch in result),
            by_scene=[[step[scene] for step in each] for scene in sorted(each[0])])
    baseline = output['anti']
    for name, report in output.items():
        if name == 'anti':
            continue
        report['improved_safely'] = all(report[step]['high_speed_complete'] > baseline[step]['high_speed_complete'] and
            all(report[step][key] <= baseline[step][key] for key in baseline[step] if key.startswith('fail_') or key == 'unstable')
            for step in ('ms2', 'ms1'))
    write(root / 'holdout-paired.json', output)
    for name, result in output.items():
        print(name, result['ms2']['high_speed_complete'], result['ms1']['high_speed_complete'],
              'paired', result['paired_success'], 'primary', result['meets_primary'])


def paired_development(root, folders):
    assert len(folders) == 2
    assert read(folders[0] / 'routes.json') == read(folders[1] / 'routes.json')
    assert read(folders[0] / 'assignments.json') == read(folders[1] / 'assignments.json')
    assert read_yaml_config(folders[0] / 'config.yaml') == read_yaml_config(folders[1] / 'config.yaml')
    cases = read(root / 'protocol.json')['validation']
    sets = [{(row['route'], row['method'], row['scene']): row for row in episodes(folder, cases)} for folder in folders]
    assert sets[0].keys() == sets[1].keys()
    by_cell = {(route, method) for route, method, scene in sets[0]}
    result = []
    for route, method in sorted(by_cell):
        paired = [[step[route, method, row['scene']] for step in sets] for row in cases]
        summaries = [summarize([pair[index] for pair in paired]) for index in (0, 1)]
        shared = sum(all(row['stage_success'] for row in pair) for pair in paired)
        result.append(dict(route=route, method=method, ms2=summaries[0], ms1=summaries[1], shared=shared, pairs=paired))
        print('PAIRED', route, method, 'complete', [report['stage_success'] for report in summaries], 'shared', shared,
              'support', [report['support'] for report in summaries], 'transport', [report['transport'] for report in summaries],
              'safety', [report['unstable'] for report in summaries], flush=True)
    return result


def stage_evidence(root, folders, route, minimum_shared):
    result = paired_development(root, folders)
    eligible = [entry for entry in result if entry['route'] == route and entry['method'] != 'anti' and
                entry['shared'] >= minimum_shared]
    weights = read(folders[0] / 'weights.json')
    assert weights == read(folders[1] / 'weights.json')
    for entry in eligible:
        entry['checkpoint'] = weights[entry['method']]
        entry['sha256'] = digest(Path(entry['checkpoint']))
    return dict(route=route, minimum_shared=minimum_shared, eligible=eligible,
                advancement_allowed=bool(eligible), sources=[str(folder) for folder in folders])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('phase', choices=('physics', 'development', 'select', 'final', 'paired-development', 'stage-evidence'))
    parser.add_argument('--prefix', default='physics')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--folder', type=Path, action='append', default=[])
    parser.add_argument('--route', type=int, default=0)
    parser.add_argument('--minimum-shared', type=int, default=2)
    args = parser.parse_args()
    if args.phase == 'physics':
        physics(args.root, args.prefix, args.output)
    elif args.phase == 'development':
        write(args.root / f'{args.prefix}-development.json', development(args.folder))
    elif args.phase == 'select':
        select(args.root, args.folder, dict(basic='basic-', improved='improved-'))
    elif args.phase == 'paired-development':
        write(args.output or args.root / f'{args.prefix}-paired.json', paired_development(args.root, args.folder))
    elif args.phase == 'stage-evidence':
        write(args.output or args.root / f'{args.prefix}-stage.json',
              stage_evidence(args.root, args.folder, args.route, args.minimum_shared))
    else:
        final(args.root)
