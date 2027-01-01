"""Open-loop full-net screening with suspended contact hypotheses, not a flight score."""

from argparse import ArgumentParser, Namespace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from omni_drones.planning.net_dynamics import CORNERS, REST, equilibrium
from omni_drones.planning.net_attachment import PROFILES
from research.common.runtime import save_csv
from research.transport.prediction import library, projection
from .reference import DT, tables, scenario


HYPOTHESES = ((.2,[.4]*3,False,[0.,0.,0.]),(.10,[.45]*3,False,[12.,-8.,35.]),
              (.3,[.35,.40,.45],False,[-15.,12.,55.]),(.15,[.35]*3,True,[0.,0.,0.]),
              (.3,[.45]*3,True,[0.,0.,0.]))


def prediction(function,start,commands,target,shape,hypothesis,ms=2,velocity=None,acceleration=0.):
    mass,dimensions,sphere,angles = hypothesis
    initial = np.zeros(486)
    initial[485] = acceleration
    origin = start-[0.,0.,shape[:,2].mean()]
    initial[:108] = (shape+origin).ravel()
    tips = REST[CORNERS]+origin
    drones = tips+[0.,0.,.975]
    initial[216:228] = tips.ravel()
    initial[240:252] = drones.ravel()
    initial[276:279] = target
    if velocity is not None:
        initial[279:282] = velocity
    initial[282:286] = Rotation.from_euler('xyz',angles,degrees=True).as_quat()[[3,0,1,2]]
    initial[481:484] = np.array(dimensions)/2
    initial[484] = sphere
    drive = commands.copy()
    drive[:,0] += drones
    steps = 8//ms
    values = np.repeat(drive.reshape(-1,36),steps,axis=0)
    output = np.zeros((len(commands),25))
    function(len(output),steps,6 if acceleration else 5,0,0,80.,.2,30.,.61,3.,mass,*projection(np.empty((108,0))),initial,values,output)
    if not np.isfinite(output).all():
        raise ValueError('Non-finite pickup prediction')
    return output


def metrics(output,speed):
    contact = np.flatnonzero(output[:,22])
    depth = output[:,17].max()
    tip = output[:,13:17].max()
    if not len(contact) or depth>.045:
        return dict(valid=0,cost=1000.+100*depth,tip=tip,depth=depth,speed=0.,force=0.,slide=0.,support=0.)
    begin = contact[0]
    post = output[begin:]
    slide = np.linalg.norm(post[:,3:5],axis=1).max()
    support = post[-63:,20].mean()
    peak = post[:,23].max()
    velocity = post[0,21]
    safe = tip<=.12 and slide<.62 and support>.92 and velocity>(4.5 if speed>=4.5 else .9*speed)
    cost = 50*(not safe)+10.*max(0.,speed-velocity)+20.*slide+peak*.2+tip*50.+depth*80.+20.*(1-support)
    return dict(valid=int(safe),cost=cost,tip=tip,depth=depth,speed=velocity,force=peak,slide=slide,support=support)


def intercept_search(root,filename,count):
    function = library(root,True,'smooth')
    shape = equilibrium(REST[CORNERS],80.,connector=PROFILES['D'])
    start = np.array([-10.8,0.,2.56])
    target = np.array([0.,0.,3.2])
    speed = 4.97
    clock = np.arange(0.,43.2/speed+5.,DT)-3.
    args = Namespace(speed=speed,height=-.425,pitch=.155,rise=.35,spread=-.038,cushion=0.,variant=1,sweep=None)
    hypotheses = [HYPOTHESES[0]]
    for identifier in range(8303000,8303009):
        case = scenario(identifier,'generalization')
        hypotheses.append((case['mass_kg'],case['dimensions'],case['shape']=='sphere',np.rad2deg(case['rpy'])))
    candidates = qmc.LatinHypercube(d=6,seed=6429).random(count)
    names = ('shift','lift','tilt','begin','duration','offset')
    records = []
    for index,spec in enumerate(candidates):
        args.intercept = (np.array([-.08,.06,-.24,-.51,.47,-.1])+spec*[.19,.11,.12,.18,.17,.15]).tolist()
        packet,mid = tables(args,[start],[target],clock)
        drive = packet[0][clock<mid+1.45,0]
        if drive[780:1000,2,:,2].min() < -7.8 or drive[780:1000,2,:,2].max()>7.2:
            continue
        costs = []
        for hypothesis in hypotheses:
            output = prediction(function,start,drive,target,shape,hypothesis)
            result = metrics(output,speed)
            slide = np.linalg.norm(output[-100:,3:5],axis=1).max()
            costs.append(1000*np.clip(result['tip']-.105,0.,.12)+55*(result['speed']<4.55)
                         +50*(result['support']<.93)+60*(result['depth']>.04)+20*(slide>.57)
                         +200*max(0.,result['tip']-.12))
        records.append(dict(slot=index,cost=np.mean(costs),**dict(zip(names,args.intercept))))
    save_csv(root/filename,records)
    print(min(records,key=lambda row:row['cost']))


def screen(root,speed,filename,heights,pitches,rises):
    function = library(root,True,'smooth')
    shape = equilibrium(REST[CORNERS],80.,connector=PROFILES['D'])
    start = np.array([-10.8,0.,2.56])
    target = np.array([0.,0.,3.2])
    clock = np.arange(0.,21.6/speed+4.6,DT)-3.
    records = []
    for index,(height,pitch,rise) in enumerate(product(heights,pitches,rises)):
        args = Namespace(speed=speed,height=height,pitch=pitch,rise=rise,spread=0.,cushion=0.,variant=1,sweep=None)
        packet,mid = tables(args,[start],[target],clock)
        command = packet[0][:,0]
        stats = []
        for number,case in enumerate(HYPOTHESES):
            output = prediction(function,start,command,target,shape,case)
            result = metrics(output,speed)
            stats.append(result)
            records.append(dict(slot=index,case=number,height=height,pitch=pitch,rise=rise,**result))
        print(index,round(height,3),pitch,rise,sum(row['valid'] for row in stats),round(sum(row['cost'] for row in stats),2),
              'nominal',np.round(list(stats[0].values()),3),flush=True)
    save_csv(root/filename,records)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('speed',type=float)
    parser.add_argument('filename')
    parser.add_argument('--intercepts',type=int,default=0)
    options = parser.parse_args()
    if options.intercepts:
        if options.speed!=4.97:
            parser.error('The intercept search is calibrated at 4.97 m/s')
        intercept_search(options.root,options.filename,options.intercepts)
    else:
        screen(options.root,options.speed,options.filename,np.arange(-.72,-.31,.05),[-.06,0.,.06,.10],[.2,.45,.7])
