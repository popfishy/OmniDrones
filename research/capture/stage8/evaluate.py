"""Disjoint paired development, review, held-out and stress flights."""

import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from research.common.runtime import read, write
from research.capture.stage7.series import acceptance, paired
from .scenarios import ROUTES, draw


TASKS = [('nominal','line',20,10),('original','line',90,18),('original','paper-circle',90,18)]
TASKS += [('wide',route,90,18) for route in ROUTES]
TASKS += [('low','line',18,0),('empty','line',50,0)]
STRESS = [(domain,'paper-circle',18,0) for domain in ('distance','height','speed','occlusion','boundary')]
BASE = {'develop':8900000,'review':9000000,'acceptance':9100000,'stress':9200000}


def batch(root,method,checkpoint,route,domain,base,count,ms,index=0,control=None):
    tag = f'{method}-{route}-{domain}-{base}-{count}-{ms}'
    log = root/(tag+'.log')
    if not log.exists():
        command = [sys.executable,'-u','-m','research.capture.stage8.run','--output',str(root),
                   '--method',method,'--base',str(base),'--index',str(index),'--count',str(count),
                   '--domain',domain,'--route',route,'--ms',str(ms)]
        if checkpoint:
            command += ['--checkpoint',str(checkpoint)]
        if control:
            command += ['--control',str(control)]
        with log.open('x') as stream:
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
    completed = [line.split()[1] for line in log.read_text().splitlines() if line.startswith('COMPLETE ')]
    if len(completed)!=1:
        raise RuntimeError(f'Incomplete allocation: {log}')
    folder = Path(completed[0])
    config = read(folder/'config.json')
    if config.get('control',{})!=(read(control) if control else {}):
        raise ValueError('Controller mismatch')
    if [config[key] for key in ('method','route','domain','ms','checkpoint','train','video')] != [method,route,domain,ms,str(checkpoint or ''),False,False]:
        raise ValueError('Incompatible flight configuration')
    cases = [draw(base+slot,index+slot,domain) for slot in range(count)]
    if read(folder/'scenes.json')!=cases:
        raise ValueError('Scenario mismatch')
    with (folder/'episodes.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(row['scene']) for row in rows]!=list(range(base,base+count)):
        raise ValueError('Missing allocated scene')
    from .run import replay
    recalculated = replay(folder)
    if len(recalculated)!=count or any(str(record[key])!=row[key] for record,row in zip(recalculated,rows)
                                       for key in ('scene','captured','arrived','actual','passed','reason')):
        raise ValueError('Scoring replay mismatch')
    if any(row['hard_stop_s'] for row in rows):
        raise RuntimeError(f'Physics hard stop: {folder}')
    print(tag,counts(rows),flush=True)
    return rows


def counts(rows):
    groups = [sum(int(row['actual']) for row in rows if int(row['group'])==group) for group in range(9)]
    return dict(count=len(rows),groups=groups,tip_peak=max(float(row['tip_mm']) for row in rows),
                tip_fail=sum(float(row['tip_mm'])>120. for row in rows),**{key:sum(int(row[key]) for row in rows)
        for key in ('captured','arrived','actual','passed','false_positive')})


def targets(scores,ideal=False):
    groups = scores['groups']
    totals = [scores[key] for key in ('captured','arrived','actual','passed')]
    totals += [min(sum(groups[start:start+3]) for start in (0,3,6)),min(groups),
               scores['joint']['actual'],scores['joint']['passed']]
    limits = [90,89,86,81,27,8,17,15] if ideal else [86,86,81,72,24,7,15,13]
    if scores['tip_fail']>(0 if ideal else 2) or any(value<limit for value,limit in zip(totals,limits)):
        return False
    for source in ('main','paired'):
        stats = scores['stage7'][source]
        for key,limit in [('rms',(.15,.25) if ideal else (.20,.30)),('error_1500_g',(10.,20.) if ideal else (15.,30.))]:
            if any(value is None or value>bound for value,bound in zip(stats[key],limit)):
                return False
    return True


def paired_difference(first,second,key):
    paired(first,second)
    if not first or len(first)!=len(second):
        raise ValueError('Unbalanced method comparison')
    previous = {row['scene']:int(row[key]) for row in first}
    delta = np.array([int(row[key])-previous[row['scene']] for row in second])
    draws = np.random.default_rng(13201).choice(delta,(5000,len(delta))).mean(1)
    return dict(change=float(delta.mean()),ci95=np.percentile(draws,[2.5,97.5]).tolist(),
                gains=int((delta>0).sum()),losses=int((delta<0).sum()))


def eligible(rows):
    groups = [sum(int(row['actual']) for row in rows if int(row['group'])==group) for group in range(9)]
    return len(rows)==45 and sum(groups)>=36 and min(groups)>=3 and not any(row['hard_stop_s'] for row in rows)


def run(root,method,checkpoint,phase,control=None):
    root.mkdir(exist_ok=True,parents=True)
    settings = read(control) if control else {}
    fixed_control = root/'control.json'
    if not fixed_control.exists() and phase in ('develop','review'):
        write(fixed_control,settings)
    if read(fixed_control)!=settings:
        raise ValueError('Controller changed after selection')
    if method.startswith('R'):
        if not checkpoint:
            raise ValueError('Missing policy')
        fixed = root/(method+'.pt')
        if not fixed.exists():
            if phase not in ('develop','review'):
                raise ValueError('Unreviewed checkpoint')
            shutil.copyfile(checkpoint,fixed)
        elif checkpoint.resolve()!=fixed.resolve():
            import torch
            original,current = [torch.load(path,map_location='cpu') for path in (checkpoint,fixed)]
            if any(not torch.equal(value,current['network'][key]) for key,value in original['network'].items()):
                raise ValueError('Policy changed since review')
        checkpoint = fixed
    if phase in ('acceptance','stress'):
        if method not in ('M3','R1','R2') or not all(read(root/(name+'-review.json')).get('eligible')
                                                     for name in ('M3','R1','R2')):
            raise ValueError('Review not passed; keep test closed')
    result = {}
    tasks = STRESS if phase=='stress' else TASKS
    for number,(domain,route,count,pairs) in enumerate(tasks):
        if phase in ('develop','review'):
            if domain!='wide' or route=='s-curve':
                continue
            count,pairs = (18,0) if phase=='develop' else (45,0)
        base = BASE[phase]+number*1000
        main = batch(root,method,checkpoint,route,domain,base,count,2,control=fixed_control)
        scores = counts(main)
        if pairs:
            other = batch(root,method,checkpoint,route,domain,base,pairs,1,control=fixed_control)
            scores.update(one_ms=counts(other),joint=paired(main,other))
            if count==90:
                scores['stage7'] = acceptance(main,other)
                scores.update(basic=targets(scores),ideal=targets(scores,True))
        if phase=='review':
            scores['eligible'] = eligible(main)
        result[domain+'-'+route] = scores
    if phase=='review':
        result['eligible'] = len(result)==4 and all(score['eligible'] for score in result.values())
    write(root/(method+'-'+phase+'.json'),result)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--method',choices=['M1','M2','M3','R1','R2'],required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--control',type=Path)
    parser.add_argument('--phase',choices=BASE,required=True)
    print(run(**vars(parser.parse_args())))
