"""Sample the simulator independently of the observations given to the planner."""

import numpy as np

from research.capture.stage8.scenarios import draw, target_stream
from research.capture.stage7.reference import DT


def scene(identifier,index):
    random = np.random.default_rng(identifier+7600000)
    case = draw(identifier,index,'wide')
    layout = (index+index//9)%3
    while True:
        start = random.uniform([-19,-19,2.3],[19,19,2.9])
        center = random.uniform([-3,-3,2.9],[3,3,3.5])
        goal = random.uniform([-27,-27,2.8],[27,27,4.5])
        incoming,outgoing = (center-start)[:2],(goal-center)[:2]
        distance,remaining = map(np.linalg.norm,(incoming,outgoing))
        if 9<=distance<=18 and 12<=remaining<=25:
            turn = np.arccos(np.clip(incoming@outgoing/(distance*remaining),-1.,1.))
            if int(np.digitize(turn,[np.pi/3,2*np.pi/3]))==layout:
                break
    del case['speed']
    return dict(case,start=start.tolist(),center=center.tolist(),goal=goal.tolist(),layout=layout)


def woodland(identifier,index):
    case = draw(identifier,index,'wide')
    random = np.random.default_rng(identifier+7600000)
    while True:
        start = random.uniform([-30.,-3.,2.3],[-19.,3.,2.9])
        target = random.uniform([-12.,-1.,2.9],[-9.,1.,3.5])
        if 9.<=np.linalg.norm((target-start)[:2])<=18.:
            break
    return dict(case,start=start.tolist(),center=target.tolist(),goal=[26.,0.,float(random.uniform(3.,4.))])


def observe(case,nodes,bodies,horizon,empty_offset=None):
    random = np.random.default_rng(case['id']+8600000)
    noise = case['sensors'][2]
    node_noise = random.normal(0.,noise,nodes.shape if empty_offset is None else (36,3))
    if empty_offset is None:
        start = (nodes+node_noise).mean(0)
    else:
        start = nodes.mean(0)+empty_offset+node_noise.mean(0)
    markers = bodies+random.normal(0.,noise,bodies.shape)
    east = (markers[1]+markers[3]-markers[0]-markers[2])/2
    if 'motion' in case:
        return dict(start=start,yaw=np.arctan2(east[1],east[0])),None,None
    preflight = round(.6/DT)
    measurements,age = target_stream(case,horizon+preflight+1)
    if age[preflight]>.2:
        raise ValueError('No recent measurement at launch')
    return dict(start=start,yaw=np.arctan2(east[1],east[0]),target=measurements[preflight],
                goal=np.array(case['goal'])),measurements[preflight:],age[preflight:]
