"""Generate repeatable online commands without exposing them to the planner early."""

import argparse
from pathlib import Path

import numpy as np

from research.capture.stage7.reference import DT
from research.common.runtime import write
from .execute import load
from omni_drones.planning.net_clearance import Forest
from .splice import norm
from .forest import BOUNDS,MARGIN
from omni_drones.planning.net_search import ConfigurationSearch,gap_grid,grid_path


def alternative(case,trees,position):
    random = np.random.default_rng(case['id']+5412)
    check = ConfigurationSearch(trees,[[1.52,1.52]],MARGIN,BOUNDS)
    independent = gap_grid(trees,BOUNDS,.125,0.,np.zeros(2))-1.035
    for target in random.uniform([-6.,-6.],[6.,6.],(400,2)):
        point = position[:2]+target
        if norm(target)<3. or abs(point).max()>19. or norm(point-case['goal'][:2])<2.:
            continue
        if check.gap(point,0.,np.full(2,.93))>.27 and len(grid_path(independent,case['start'][:2],point,.125)):
            return [*point,float(random.uniform(3.,3.6))]
    raise ValueError('No alternative destination')


def districts(case,trees,count):
    from scipy.ndimage import label
    previous = np.array(case['goal'][:2])
    field = gap_grid(trees,BOUNDS,.125,0.,np.zeros(2))
    zones,_ = label(field>1.035)
    zone = zones[tuple(np.rint((previous+BOUNDS)*8).astype(int))]
    if not zone:
        raise ValueError('Initial destination has insufficient clearance')
    cells = np.argwhere((zones==zone)&(field>1.48))/8.-BOUNDS
    forest = Forest(trees)
    visited = np.array([case['start'][:2],previous])
    random = np.random.default_rng(case['id']+8901)
    for index in range(count):
        separation = norm(cells[:,None]-visited).min(1)
        distance = norm(cells-previous)
        valid = np.flatnonzero((separation>=4.)&(distance>=9.)&(distance<=24.))
        choices = random.permutation(valid)[:100]
        if len(choices):
            blocked = forest.capsules(np.broadcast_to(previous,(len(choices),2)),cells[choices],0.)<=0.
            choices = choices[blocked]
        if not len(choices):
            raise ValueError(f'Not enough distinct obstructed goals for {case["id"]}: {index}/{count}')
        previous = cells[choices[separation[choices].argmax()]]
        visited = np.vstack((visited,previous))
        yield [*previous,3.2]


def commands(case,ref,trees,mode):
    ticks = np.flatnonzero(ref[2])
    when = ticks[0]+round(2.1/DT)
    if mode=='continue':
        return [(len(ref[0])+450,next(districts(case,trees,1)))]
    if mode=='long':
        return [(when+875*index,point) for index,point in enumerate(districts(case,trees,10))]
    position = ref[0][min(when,len(ref[0])-1),0]+case['start']
    other = alternative(case,trees,position)
    if mode=='return':
        return [(when,'home')]
    if mode=='replace':
        return [(when,other),(when+8,'home'),(when+18,case['goal']),(when+24,other)]
    if mode=='reject':
        return [(when,[*trees[0][:2],3.2]),(when+15,[25.,0.,3.2]),(when+50,'home')]
    return [(when,other)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('routes',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--mode',choices=('return','continue','replace','reject','long','change','matrix','extended'),default='change')
    parser.add_argument('--count',type=int,default=1)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--levels',nargs='+',type=int,default=[1,2,3])
    args = parser.parse_args()
    requests = []
    for index in range(args.count):
        for offset,level in enumerate(args.levels):
            slot = index*len(args.levels)+offset
            case,ref,trees = load(args.routes,level,args.index+index,2,False)
            mode = ('change','replace','return')[index%3] if args.mode=='matrix' else args.mode
            if mode=='extended':
                mode = 'continue' if index<3 else 'reject' if index<9 else 'long'
            for tick,target in commands(case,ref,trees,mode):
                requests.append(dict(time=(tick+offset*5)*DT,slot=slot,goal=target,mode=mode))
    if args.output.exists():
        raise FileExistsError(args.output)
    write(args.output,requests)


if __name__=='__main__':
    main()
