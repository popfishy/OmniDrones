"""Robust intercept search using full-net C++ replays on development cases."""

import argparse
from pathlib import Path
import numpy as np
from scipy.stats import qmc

from omni_drones.planning.net_dynamics import CORNERS,REST,equilibrium
from omni_drones.planning.net_attachment import PROFILES
from research.common.runtime import save_csv,write
from research.capture.stage7.screen import prediction,metrics
from research.transport.prediction import library
from research.capture.stage7.reference import DT,tables
from .plans import intercept
from .scenarios import draw,frame,target_stream


def search(root,count):
    function = library(root,True,'smooth')
    shape = equilibrium(REST[CORNERS],80.,connector=PROFILES['D'])
    scenarios = []
    for slot in range(18):
        case = draw(8830000+slot,slot,'wide')
        axes = frame(case['yaw'])
        start = case['start']@axes.T
        center = case['center']@axes.T
        target = target_stream(case,6000)[0][375]@axes.T
        angles = np.rad2deg(np.asarray(case['rpy'])-[0.,0.,case['yaw']])
        payload = case['mass_kg'],case['dimensions'],case['shape']=='sphere',angles
        scenarios.append((case,start,center,target,payload))
    rows = []
    candidates = qmc.LatinHypercube(4,seed=7791).random(count)*2.-1.
    for slot,change in enumerate(np.vstack((np.zeros(4),candidates))):
        scores = []
        for case,start,center,target,payload in scenarios:
            args = intercept(case,start,target)
            args.intercept = adjusted(args.intercept,change,case['speed'])
            clock = np.arange(0.,args.approach+4.5,DT)-3.
            packet,mid = tables(args,[start],[target],clock)
            output = prediction(function,start,packet[0][:,0],center,shape,payload)
            scores.append(metrics(output,case['speed']))
        losses = np.array([score['cost'] for score in scores])
        row = dict(slot=slot,change=change.tolist(),safe=sum(score['valid'] for score in scores),
                   worst_tip=max(score['tip'] for score in scores),worst_depth=max(score['depth'] for score in scores),
                   objective=float(.65*losses.mean()+.35*np.sort(losses)[-4:].mean()))
        rows.append(row)
    save_csv(root/'intercepts.csv',rows)
    best = min(rows,key=lambda row:(-row['safe'],row['objective']))
    write(root/'candidate.json',best)
    print('BASE',rows[0],'CANDIDATE',best)


def adjusted(params,change,speed):
    shift,lift,tilt,begin,duration,offset = params
    return [shift,lift+.018*change[0],tilt+.022*change[1],begin+.048*change[2]*4.97/speed,
            duration+.045*change[3],offset]


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--count',type=int,default=64)
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True,parents=True)
    search(args.root,args.count)
