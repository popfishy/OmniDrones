"""Read-only decision table for the MSD flight prerequisites."""

import argparse
import csv
from pathlib import Path

from research.common.runtime import read, save_csv


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def prerequisites(root, mode, level, count):
    errors = []
    windows = root/'model'/'msd'/mode/'windows.json'
    if not windows.is_file():
        return ['no_predictions']
    report = read(windows)
    if report['net']!='msd' or report['mode']!=mode:
        raise ValueError('Wrong prediction source')
    for drive in ('measured','planned'):
        metrics = report['metrics'][f'{drive}-{count}']
        if metrics['cases']!=60 or metrics['rejected']:
            errors.append(drive+'_windows')
    static = rows(root/'diagnostics'/f'static-{mode}.csv')
    if len(static)!=60 or any(float(row['force'])>.05 or float(row['sag'])>.02 for row in static):
        errors.append('static')
    frequency = [row for row in rows(root/'diagnostics'/f'decay-{mode}.csv') if int(row['modes'])==count]
    if len(frequency)!=8 or any(float(row['error'])>.2 for row in frequency):
        errors.append('decay')
    stress = [row for row in rows(root/'diagnostics'/f'stress-{mode}.csv')
              if row['variant']==f'multi{count}' and int(row['level'])<=level]
    if len(stress)!=10*(level+1):
        errors.append('stress_incomplete')
    if any(int(row['missed']) or int(row['missed_cap']) or int(row['late']) for row in stress):
        errors.append('stress_warning')
    if any(float(row['tension'])>.2 or float(row['center'])>.1 or float(row['relative'])>.1 for row in stress):
        errors.append('stress_error')
    if report['scope']=='low-amplitude windows only':
        errors.append('no_maneuver_validation')
    else:
        raise ValueError('Unrecognized prediction scope')
    return errors


def assess(root, routes):
    records = []
    command = read(root/'diagnostics/command-replay.json')
    for folder in sorted((root/'planner'/'terminal').iterdir()):
        stats = read(folder/'audit.json')
        initial = read(root/'planner'/'curves'/folder.name/'audit.json')
        route, mode, level = initial['route'], initial['mode'], initial['level']
        if route not in routes:
            continue
        reasons = prerequisites(root,mode,level,initial['internal_modes'])
        reasons.extend(stats['rejected'])
        if any(row['first_failure_s'] is not None for row in command[folder.name]):
            reasons.append('predicted_unsafe')
        if mode=='loaded':
            reasons.append('no_empty_development_pass')
        if max(initial['gradients'])>1e-4:
            reasons.append('gradient')
        records.append(dict(slot=len(records),mode=mode,route=route,level=level,reference=folder.name,
                            reasons='|'.join(reasons),state='blocked' if reasons else 'requires_flight_audit',
                            flown=0, independent_review=0))
    if not records:
        raise ValueError('No offline candidates')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',choices=['screen'],required=True)
    parser.add_argument('--routes',nargs='+',default=['brake-line','paper-circle','spatial','figure-eight'])
    parser.add_argument('--net',choices=['msd'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    root = args.output.parent if args.output.name=='episodes' else args.output
    records = assess(root,args.routes)
    table = root/'diagnostics'/'flight-gates.csv'
    if table.exists():
        if rows(table)!=[{key:str(value) for key,value in record.items()} for record in records]:
            raise ValueError('Existing flight screening differs; use a separate batch')
    else:
        save_csv(table,records)
    for record in records:
        print(record['reference'],record['state'],record['reasons'])
