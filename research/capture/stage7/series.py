"""Run paired experiments in separate Isaac processes and audit completed assignments."""

import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from research.common.runtime import read,write
from .reference import scenario
from .score import evaluate


BASE = {'nominal':8200000,'generalization':8300000,'mission':8400000}


def review_base(stage,level):
    return BASE[stage]+level*1000+(1500 if stage=='generalization' and level==3 else 500)


def summary(rows):
    result = {key:sum(int(row[key]) for row in rows) for key in ('high_speed','arrived','actual','passed','false_positive')}
    result['count'] = len(rows)
    for key in ('actual','passed'):
        result[key+'_groups'] = [sum(int(row[key]) for row in rows if int(row['group'])==group) for group in range(9)]
    for key in ('rms','error_250_g','error_500_g','error_1000_g','error_1500_g'):
        values = sorted(float(row[key]) if row[key] not in ('',None) else np.inf for row in rows)
        result[key] = [float(np.percentile(values,quantile)) if np.isfinite(values[int(np.ceil((len(values)-1)*quantile/100))]) else None for quantile in (50,90)]
    result['failure'] = {reason:sum(item['reason']==reason for item in rows) for reason in sorted(set(row['reason'] for row in rows)) if reason}
    return result


def paired(first,second):
    index = {row['scene']:row for row in first}
    if len(index)!=len(first) or len(set(row['scene'] for row in second))!=len(second):
        raise ValueError('Duplicate allocation')
    for row in second:
        other = index[row['scene']]
        if any(other[key]!=row[key] for key in ('group','shape','mass')):
            raise ValueError('Changed paired scenario')
    return {key:sum(int(row[key])*int(index[row['scene']][key]) for row in second) for key in ('actual','passed')}


def acceptance(main,other):
    if len(main)!=90 or len(other)!=18 or [row['scene'] for row in other]!=[row['scene'] for row in main[:18]]:
        raise ValueError('Missing or reordered assignments')
    two,one = summary(main),summary(other)
    common = paired(main,other)
    groups = two['actual_groups']
    practical = two['actual']>=72 and min(groups)>=6 and min(sum(groups[start:start+3]) for start in (0,3,6))>=21 and common['actual']>=13
    strict = two['passed']>=81 and min(two['passed_groups'])>=8 and common['passed']>=15
    for result in (two,one):
        for key,limits in [('rms',(.2,.3)),('error_1500_g',(15.,30.))]:
            strict &= all(value is not None and value<=limit for value,limit in zip(result[key],limits))
    return dict(main=two,paired=one,common=common,practical=bool(practical),strict=bool(strict))


def flight(root,tag,stage,base,count,ms,method,settings,require_existing=False):
    log = root/'logs'/(tag+'.log')
    if not log.exists():
        if require_existing:
            raise ValueError(f'Missing review: {tag}')
        if shutil.disk_usage(root).free<30*1024**3:
            raise RuntimeError('Less than 30 GB free')
        options = [word for key in ('speed','height','rise','pitch','spread','cushion') for word in ('--'+key,str(settings[key]))]
        if settings.get('intercept'):
            options.extend(['--intercept',*map(str,settings['intercept'])])
        arguments = [sys.executable,'-m','research.capture.stage7.run','--output',str(root),'--stage',stage,
                     '--base',str(base),'--count',str(count),'--ms',str(ms),'--variant',str(method),*options]
        with log.open('x') as stream:
            subprocess.run(arguments,stdout=stream,stderr=subprocess.STDOUT,check=True)
    outputs = [line[9:] for line in log.read_text().splitlines() if line.startswith('COMPLETE ')]
    if len(outputs)!=1:
        raise RuntimeError(f'Incomplete Isaac run: {log}')
    folder = Path(outputs[0])
    config = read(folder/'config.json')
    if [config[key] for key in ('stage','base','count','ms','variant')]!=[stage,base,count,ms,method]:
        raise ValueError(f'Assignment mismatch: {folder}')
    if config['sweep'] or config['video'] or config['stress']!='none':
        raise ValueError('Only paired fixed main flights')
    if any(config.get(key)!=settings.get(key) for key in ('speed','height','rise','pitch','spread','cushion','intercept')):
        raise ValueError('Changed controller settings')
    if read(folder/'scenes.json')!=[scenario(identifier,stage) for identifier in range(base,base+count)]:
        raise ValueError('Changed scene parameters')
    with (folder/'episodes.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    replayed = evaluate(folder)
    if len(rows)!=count or any(str(item[key])!=row[key] for row,item in zip(rows,replayed) for key in ('scene','actual','arrived','passed','reason')):
        raise RuntimeError('Invalid scores')
    print(tag,summary(replayed),flush=True)
    return replayed


def run(root,phase,stage,level,settings):
    if phase=='acceptance':
        raise ValueError('Use the joint acceptance command')
    count = (10 if phase=='develop' else 20) if stage=='nominal' else (18 if phase=='develop' else 45)
    base = review_base(stage,level) if phase=='review' else BASE[stage]+level*1000
    groups = [0,1,2,3,4] if phase=='develop' else [4]
    for method in groups:
        tag = f'{stage}-{phase}-C{level}-A{method}'
        results = flight(root,tag,stage,base,count,2,method,settings)
        write(root/(tag+'.json'),summary(results))


def independent(root,settings):
    if settings['speed']<=4.5:
        raise ValueError('High-speed reference required')
    selection = root/'selected.json'
    if selection.exists():
        if read(selection)!=settings:
            raise ValueError('Selection already fixed')
    else:
        for stage in BASE:
            count = 20 if stage=='nominal' else 45
            rows = flight(root,f'{stage}-review-C3-A4',stage,review_base(stage,3),count,2,4,settings,True)
            minimum = 18 if stage=='nominal' else 36
            if sum(row['actual'] for row in rows)<minimum or (stage!='nominal' and min(summary(rows)['actual_groups'])<3):
                raise ValueError(f'No independent evaluation before development passes: {stage}')
        write(selection,settings)
    for index,stage in enumerate(BASE):
        start = 8700000+index*10000
        count = 10 if stage=='nominal' else 18
        main = []
        size = 20 if stage=='nominal' else 45
        for batch in range(1 if stage=='nominal' else 2):
            main.extend(flight(root,f'{stage}-blind-{batch}',stage,start+batch*size,size,2,4,settings))
        other = flight(root,f'{stage}-paired',stage,start,count,1,4,settings)
        if stage=='nominal':
            result = dict(main=summary(main),paired=summary(other),common=paired(main,other),practical=summary(main)['actual']>=18)
        else:
            result = acceptance(main,other)
        write(root/(stage+'-acceptance.json'),result)
    for index,stage in enumerate(('generalization','mission'),1):
        results = {}
        for method in (0,1,2,3):
            control = flight(root,f'{stage}-control-A{method}',stage,8700000+index*10000,18,2,method,settings)
            results[f'A{method}'] = summary(control)
        write(root/(stage+'-controls.json'),results)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('phase',choices=('develop','review','acceptance'))
    parser.add_argument('settings',type=Path)
    parser.add_argument('--stage',choices=tuple(BASE),default='nominal')
    parser.add_argument('--level',type=int,choices=(1,2,3),default=3)
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True,parents=True)
    (args.root/'logs').mkdir(exist_ok=True)
    selected = read(args.settings)
    if args.phase=='acceptance':
        independent(args.root,selected)
    else:
        run(args.root,args.phase,args.stage,args.level,selected)
