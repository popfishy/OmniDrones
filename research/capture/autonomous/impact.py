"""Search one common interception adjustment, only on development measurements."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from research.common.runtime import read,write
from .planner import plan
from .screen import screen


def evaluate(candidate,root,requests,profile):
    scores = []
    for request in requests:
        ref = plan(**request,method='P0' if profile else 'P1',control={'yield_profile' if profile else 'impact':candidate})
        metrics = screen(root,request,ref)
        scores.extend(metrics['trials'])
    cost = np.array([1200*max(0.,row['tip']-.105)+100*max(0.,4.58-row['speed'])+
                     150*max(0.,.95-row['support'])+100*max(0.,row['slide']-.42)+
                     2500*max(0.,row['depth']-.036)+20*(1-row['valid']) for row in scores])
    return dict(impact=list(candidate),loss=float(cost.mean()+.2*cost.max()),
                feasible=sum(row['valid'] for row in scores),count=len(scores),
                tip_mm=float(max(row['tip'] for row in scores)*1000.))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output')
    parser.add_argument('--profile',action='store_true')
    args = parser.parse_args()
    requests = [{key:np.asarray(row[key]) for key in ('start','target','goal','yaw')}
                for row in read(args.root/'pilot/requests.json')]
    shifts = qmc.Sobol(7,seed=5321).random_base2(8)
    candidates = np.vstack([np.zeros(7),(shifts-.5)*[.22,.14,.15,.15,.15,.14,.14]])
    baseline = np.zeros(7)
    if args.profile:
        baseline = np.array([0.,0.,.2,.6,0.,1.4])
        samples = qmc.Sobol(6,seed=5322).random_base2(10)
        candidates = np.vstack([baseline,[-.23,-.22,-.04,.41,-.11,1.14]+samples*[.26,.28,.47,.43,.22,1.05]])
    with ProcessPoolExecutor(6) as workers:
        for stage,indices in enumerate(([0,1,5],range(len(requests)))):
            objective = partial(evaluate,root=args.root,requests=[requests[index] for index in indices],profile=args.profile)
            rows = sorted(workers.map(objective,candidates),key=lambda row:row['loss'])
            candidates = [baseline,*[row['impact'] for row in rows[:12]]]
            print(stage,rows[:2],flush=True)
            write(args.root/f'{args.output}-{stage}.json',rows)


if __name__=='__main__':
    main()
