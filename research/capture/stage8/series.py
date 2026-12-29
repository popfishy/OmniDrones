"""Resume the training comparison and select on development flights only."""

import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from research.common.runtime import read,write
from .evaluate import batch, run, ROUTES
from .report import summarize


def flight(root,label,module,*options):
    log = root/'logs'/(label+'.log')
    if not log.exists():
        with log.open('x') as stream:
            subprocess.run([sys.executable,'-u','-m','research.capture.stage8.'+module,'--output',str(root),
                            *map(str,options)],stdout=stream,stderr=subprocess.STDOUT,check=True)
    finished = [line for line in log.read_text().splitlines() if line.startswith('COMPLETE ')]
    if len(finished)!=1:
        raise RuntimeError(f'Inspect incomplete flight {log}')
    if module=='run':
        folder = Path(finished[0].split()[1])
        with (folder/'episodes.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        if any(row['hard_stop_s'] for row in rows):
            raise RuntimeError(f'Investigate contact hard stop: {folder}')
    summarize(root)


def record(root,method,checkpoint,route,base,index):
    policy = ['--checkpoint',checkpoint] if checkpoint else []
    flight(root,f'video-{method}-{route}-{base+index}','run','--video','--route',route,'--method',method,
           '--base',base+index,'--index',index,'--count',1,*policy)


def diagnostics(root):
    for route in ('spatial','figure-eight'):
        flight(root,'D0-'+route,'diagnose','--group','D0','--route',route,'--base',8800000,'--count',18)
        flight(root,'original-'+route,'run','--route',route,'--domain','original','--base',8800000,'--count',18)
    for route in ('line','paper-circle'):
        for method in ('M3','M2','M1'):
            flight(root,method+'-original-'+route,'run','--method',method,'--route',route,
                   '--domain','original','--base',8800000,'--count',36)


def train(root,method,seed,steps,count,control=None):
    options = ['--control',str(control)] if control else []
    subprocess.run([sys.executable,'-u','-m','research.capture.stage8.train','--output',str(root),
                    '--method',method,'--seed',str(seed),'--steps',str(steps),'--count',str(count),*options],check=True)


def validate(root,method,seed,control=None):
    folder = root/f'{method}-{seed}'
    latest = folder/'latest.pt'
    saved = torch.load(latest,map_location='cpu')
    evaluation = folder/('validation-'+str(saved['batches']))
    evaluation.mkdir(exist_ok=True)
    route = ROUTES[(saved['steps']//250000)%4]
    rows = batch(evaluation,method,latest,route,'wide',8860000+ROUTES.index(route)*1000,18,2,control=control)
    score = [sum(int(row[key]) for row in rows) for key in ('actual','passed')]
    score.append(-max(float(row['tip_mm']) for row in rows))
    write(evaluation/'result.json',dict(route=route,steps=saved['steps'],score=score))


def select(root,method,seed,control=None):
    folder = root/f'{method}-{seed}'
    latest = folder/'latest.pt'
    saved = torch.load(latest,map_location='cpu')
    evaluation = folder/('selection-'+str(saved['batches']))
    scores = run(evaluation,method,latest,'develop',control)
    rank = [min(info['actual'] for info in scores.values()),sum(info['actual'] for info in scores.values()),
            min(sum(group) for group in zip(*(info['groups'] for info in scores.values()))),
            sum(info['passed'] for info in scores.values()),-max(info['tip_peak'] for info in scores.values())]
    current = folder/'best.json'
    if not current.exists() or rank>read(current)['rank']:
        shutil.copyfile(latest,folder/'best.pt')
        write(current,dict(rank=rank,steps=saved['steps'],directory=str(evaluation)))
    return rank


def cycle(root,count,seed,budget,methods,first=250000,control=None):
    for milestone in range(first,budget+1,250000):
        for method in methods:
            if method=='R1' and milestone>2000000:
                continue
            folder = root/f'{method}-{seed}'
            marker = folder/f'completed-{milestone}.json'
            if marker.exists():
                continue
            train(root,method,seed,milestone,count,control)
            if milestone in (500000,2000000,5000000):
                select(root,method,seed,control)
            else:
                validate(root,method,seed,control)
            steps = torch.load(folder/'latest.pt',map_location='cpu')['steps']
            write(marker,dict(target=milestone,steps=steps))
            summarize(root.parent if (root.parent/'analysis.md').exists() else root)


def compare(root,count,seed):
    (root/'logs').mkdir(parents=True,exist_ok=True)
    if not (root/'checks/physics.json').exists():
        from .evaluate import paired
        checks = root/'checks'
        checks.mkdir(exist_ok=True)
        rows = [batch(checks,'M3',None,'line','wide',8820000,9,ms) for ms in (2,1)]
        write(checks/'physics.json',dict(joint=paired(*rows),max_depth=[max(float(row['depth_mm']) for row in group) for group in rows],
                                        max_drift=[max(float(row['drift']) for row in group) for group in rows]))
    record(root,'M3',None,'paper-circle',8841000,6)
    cycle(root,count,seed,500000,('R2','R1'))
    diagnostics(root)
    run(root/'model','M3',None,'develop')
    for route,index in [('spatial',4),('figure-eight',7),('paper-circle',2)]:
        record(root,'M3',None,route,8841000,index)
    cycle(root,count,seed,5000000,('R2','R1'))
    record(root,'R2',root/f'R2-{seed}'/'best.pt','paper-circle',8841000,6)
    for method in ('M3','R2','R1'):
        checkpoint = None if method=='M3' else root/f'{method}-{seed}'/'best.pt'
        review = run(root/'final',method,checkpoint,'review')
        print('REVIEW',method,review,flush=True)
    final = root/'final'
    if all(read(final/(name+'-review.json'))['eligible'] for name in ('M3','R2','R1')):
        for method in ('M3','R2','R1'):
            checkpoint = None if method=='M3' else final/(method+'.pt')
            for phase in ('acceptance','stress'):
                run(final,method,checkpoint,phase)
        record(root,'M3',None,'s-curve',8851000,1)
    for other in (seed+1,seed+2):
        cycle(root,count,other,5000000,('R2',))
    summarize(root)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--count',type=int,default=108)
    parser.add_argument('--seed',type=int,default=13201)
    compare(**vars(parser.parse_args()))
