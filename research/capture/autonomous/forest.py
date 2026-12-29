"""Unstructured transport maps and the original gate regression fixtures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from omni_drones.planning.net_search import ConfigurationSearch,STEP,gap_grid,grid_path
from research.common.runtime import save_csv,write


WIDTHS = [(1.52,1.52),(1.52,1.34)]
MARGIN = .17
BOUNDS = np.array([20.,10.])


def scatter(seed,level):
    rng = np.random.default_rng(seed)
    count = rng.integers(*[(60,101),(100,161),(160,221)][level-1])
    centers = rng.uniform(-BOUNDS+1.,BOUNDS-1.,(12,2))
    columns = []
    for _ in range(count*100):
        point = rng.uniform(-BOUNDS+.6,BOUNDS-.6) if rng.random()<.48 else centers[rng.integers(12)]+rng.normal(0.,1.55,2)
        width = rng.uniform(.15,.4)
        depth,yaw = (rng.uniform(.15,.4),rng.uniform(-np.pi,np.pi)) if rng.random()<.6 else (0.,0.)
        radius = np.hypot(width,depth)
        if (abs(point)+radius>BOUNDS).any():
            continue
        if columns:
            trees = np.asarray(columns)
            if (np.linalg.norm(trees[:,:2]-point,axis=1)<np.linalg.norm(trees[:,2:4],axis=1)+radius+.05).any():
                continue
        columns.append([*point,width,depth,yaw])
        if len(columns)==count:
            return np.array(columns)
    raise RuntimeError('Could not place forest')


def transport_map(seed,level):
    from scipy.ndimage import label
    columns = scatter(seed,level)
    step = .125
    distance = gap_grid(columns,BOUNDS,step,0.,np.zeros(2))
    free = distance>1.035
    groups,_ = label(free)
    radius = np.linalg.norm(columns[:,2:4],axis=1)
    rng = np.random.default_rng(seed+8600000)
    samples = rng.integers([-74,-34],[75,35],(4000,2))*STEP
    eligible = np.ones(len(samples),bool)
    for tree,size in zip(columns,radius):
        eligible &= np.linalg.norm(samples-tree[:2],axis=1)>1.6+size
    samples = samples[eligible]
    ids = groups[tuple(np.rint((samples+BOUNDS)/step).astype(int).T)]
    sizes = np.bincount(ids)
    for index,start in enumerate(samples):
        if not ids[index] or sizes[ids[index]]<2:
            continue
        length = np.linalg.norm(samples-start,axis=1)
        valid = np.flatnonzero((ids==ids[index])&(ids>0)&(length>=20.)&(length<=40.))
        if not len(valid):
            continue
        goal = samples[rng.choice(valid)]
        baseline = grid_path(distance-1.035,start,goal,step)
        return dict(seed=seed,level=level,start=start.tolist(),goal=goal.tolist(),columns=columns.tolist(),
                    baseline=float(np.linalg.norm(np.diff(baseline,axis=0),axis=1).sum()),yaw=rng.uniform(-np.pi,np.pi))
    return None


def map_batch(folder,base,count):
    folder.mkdir(parents=True)
    audit = []
    for level in range(1,4):
        accepted = 0
        for seed in range(base+10000*level,base+10000*(level+1)):
            scene = transport_map(seed,level)
            audit.append(dict(slot=len(audit),level=level,seed=seed,eligible=int(scene is not None)))
            if scene is not None:
                write(folder/f'{level}-{accepted:03}.json',dict(scene,index=accepted))
                accepted += 1
                if accepted==count:
                    break
        if accepted<count:
            raise ValueError('Not enough eligible maps')
    save_csv(folder/'screen.csv',audit)


def blocked_map(seed):
    rng = np.random.default_rng(seed)
    east = rng.uniform(-4.,4.)
    columns = [[east,north,.25,.4,0.] for north in np.linspace(-9.6,9.6,25)]
    return dict(seed=seed,level=0,index=seed%100,columns=columns,start=[-15.,0.],
                goal=[15.,0.],yaw=rng.uniform(-np.pi,np.pi),baseline=0.)


def generate(seed,kind):
    rng = np.random.default_rng(seed)
    columns = []
    side = rng.choice([-1,1])
    gate = float(rng.integers(-5,6)*.25)
    gap = {'F1':rng.uniform(3.2,4.),'F2':rng.uniform(1.75,1.83),
           'F3':rng.uniform(1.75,1.83),'blocked':rng.uniform(1.1,1.5)}[kind]
    bend = rng.uniform(1.5,2.6)*side if kind=='F1' else rng.uniform(-.7,.7)
    gaps = [(gate,gap)]
    if kind=='F2':
        gaps.append((6.*side,3.6))
    borders = [-10.,*[value for center,width in sorted(gaps) for value in (center-width/2,center+width/2)],10.]
    for lower,upper in zip(borders[::2],borders[1::2]):
        divisions = np.linspace(lower,upper,int(np.ceil((upper-lower)/.75))+1)
        for left,right in zip(divisions,divisions[1:]):
            columns.append([10.,(left+right)/2,rng.uniform(.24,.36),(right-left)/2,0.])
    for _ in range(450):
        east,north = rng.uniform([1.5,-9.7],[18.5,9.7])
        radius = rng.uniform(.15,.4)
        height,yaw = (rng.uniform(.15,.4),rng.uniform(-np.pi,np.pi)) if rng.random()<.18 else (0.,0.)
        outer = np.hypot(radius,height)
        center = np.interp(east,[0.,4.,8.,12.,16.,20.],[0.,bend,gate,gate,-bend,0.])
        if abs(east-10)<1. or abs(north-center)<1.75+outer:
            continue
        if kind=='F2' and abs(north-side*6.*min(1.,east/7.,(20.-east)/7.))<2.35+outer:
            continue
        if any(np.hypot(east-pos,north-lat)<outer+np.hypot(width,depth)+.08 for pos,lat,width,depth,_ in columns):
            continue
        columns.append([east,north,radius,height,yaw])
        if len(columns)>=(75 if kind=='F1' else 105):
            break
    return np.asarray(columns)


def cut_width(columns):
    intervals = sorted((north-height,north+height) for east,north,_,height,yaw in columns if east==10. and yaw==0.)
    if not intervals or intervals[0][0]>-10. or intervals[-1][1]<10.:
        return np.inf
    return max(right[0]-left[1] for left,right in zip(intervals,intervals[1:]))


def solve(columns,adaptive):
    widths = WIDTHS if adaptive else WIDTHS[:1]
    if cut_width(columns)<=min(map(min,widths))+2*MARGIN:
        return []
    search = ConfigurationSearch(columns,widths,MARGIN)
    path = search.search()
    if not all(search.edge(first,last) for first,last in zip(path,path[1:])):
        raise ValueError('Unsafe transition')
    return path


def trial(spec):
    index,seed,kind,folder = spec
    columns = generate(seed,kind)
    rows,paths = [],{}
    for adaptive in (False,True):
        begin = perf_counter()
        path = solve(columns,adaptive)
        elapsed = perf_counter()-begin
        length = np.linalg.norm(np.diff(np.array(path)[:,:2],axis=0),axis=1).sum()*STEP if path else 0.
        method = 'F1' if adaptive else 'F0'
        paths[method] = path
        rows.append(dict(slot=index*2+int(adaptive),seed=seed,kind=kind,method=method,planned=int(bool(path)),
                         gap=cut_width(columns),length=length,trees=len(columns),seconds=elapsed,
                         contracted=int(any(state[3] for state in path)),rotated=int(any(state[2] for state in path))))
    write(folder/f'{seed}.json',dict(columns=columns.tolist(),paths=paths))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--count',type=int,default=36)
    parser.add_argument('--scatter-base',type=int)
    args = parser.parse_args()
    if args.scatter_base is not None:
        return map_batch(args.folder,args.scatter_base,args.count)
    args.folder.mkdir(parents=True)
    cases = [(group*36+index,9540000+100*group+index,kind,args.folder)
             for group,kind in enumerate(('F1','F2','F3','blocked'))
             for index in range(min(18,args.count) if kind=='blocked' else args.count)]
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for pair in pool.map(trial,cases):
            rows.extend(pair)
            print(pair[0]['kind'],pair[0]['seed'],[(row['length'],row['seconds']) for row in pair],flush=True)
    save_csv(args.folder/'planning.csv',rows)


if __name__=='__main__':
    main()
