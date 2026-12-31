"""Continuous minimum-snap pickup references in local field coordinates."""

import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from omni_drones.planning.net_minco import ARMS, Solver, sample
from research.transport.payload_cases import draw_payload


DT = .008
SOURCE = Path('quality_reports/26-12-27-net_transport_stage56/slew18')
PLANNER = Path(os.environ.get('NET_TRANSPORT_PLANNER',SOURCE/'planner'))


def scenario(identifier,stage):
    random = np.random.default_rng(identifier+13000000)
    mixed = stage not in ('nominal','empty')
    index = identifier%10000 if identifier>=8700000 else identifier%500
    case = draw_payload(identifier,index)
    if not mixed:
        case.update(shape='cube',dimensions=[.4]*3,mass_kg=.2,rpy=[0.]*3,group=-1)
    start = np.array([-10.8,0.,2.56])+random.uniform(-1,1,3)*([.25,.25,.10] if mixed else [.04,.04,0.])
    center = np.array([0.,0.,3.2])+random.uniform(-.15,.15,3)*mixed
    if stage=='empty':
        center[1] = 5.
    height = random.uniform(-1.,1.,4)
    height = (height-height.mean())/np.ptp(height)*random.uniform(0.,.10)*mixed
    if stage=='check':
        height *= 0.
        center = np.array([0.,0.,3.20])
    return dict(case,center=center.tolist(),start=start.tolist(),height=height.tolist(),offset=[0.,0.])


def measurement(case,stress,until=3.):
    random = np.random.default_rng(case['id']+620000)
    times = np.arange(0.,until,.02)
    delivery = np.ceil((times+.04)/DT-1e-8)*DT
    valid = delivery<=until
    if stress=='occlusion':
        valid &= times<until-.24
    if not valid.any():
        raise ValueError('No delivered target measurements')
    readings = random.normal(case['center'],.01,(len(times),3))
    if stress=='bias':
        readings += [.01,-.01,.01]
    return readings[valid][-20:].mean(0)


def smooth(value):
    fraction = np.clip(value,0.,1.)
    return fraction**3*(10.-15.*fraction+6.*fraction**2)


def curve(solver,times,states,clock):
    duration = np.diff(times)
    coefficients = solver.forward(duration,states)
    solver.send([0])
    return sample(coefficients,duration,clock)


def line(solver,start,target,speed,height,rise,clock,approach=None):
    duration = (2.*10.8/speed if approach is None else approach)-.65
    mid = duration+.65
    times = np.array([0.,duration,mid,mid+.65,mid+2.*10.8/speed])
    knots = np.zeros((5,3,15))
    knots[0,0,:3] = start
    knots[-1,0,:3] = [10.8,0.,3.65]
    knots[1:4,0,:3] = target+[0.,0.,height]
    knots[1:4,0,0] += np.array([-.65,0.,.65])*speed
    knots[1:4,0,2] += np.array([-.65,0.,.65])*rise
    knots[1:4,1,0] = speed
    knots[1:4,1,2] = rise
    return curve(solver,times,knots,clock)[:,:,:3],mid


def derivatives(values):
    rate = np.gradient(values,DT,axis=0)
    return np.stack((values,rate,np.gradient(rate,DT,axis=0)),axis=1)


def empty_brake(relative):
    centers = np.array([1.6,2.,2.7,3.4,4.1,4.7,5.25])
    weights = np.array([.038,.0983,-.0627,.085,-.0783,.0969,-.0757])
    offset = np.exp(-.5*((relative[:,None]-centers)/.42)**2)@weights
    return derivatives(offset*smooth((relative-.88)/.60))


def tables(args,starts,targets,clock):
    solver = Solver(PLANNER/'minco')
    packets = []
    try:
        for slot,(start,target) in enumerate(zip(starts,targets)):
            speed = args.speed
            height = args.height
            pitch = args.pitch if args.variant else 0.
            if args.sweep:
                height += args.sweep[slot][0]
                pitch += args.sweep[slot][1]
            path,mid = line(solver,start,target,speed,height,args.rise,clock,getattr(args,'approach',None))
            relative = clock-mid
            pulse = smooth((relative+.85)/.7)*smooth((.8-relative)/.65)
            position = path[:,0,None,:]+np.zeros((1,4,3))
            position[:,:,2] += (.46+.055*smooth((relative-.1)/.9)-.30*smooth((relative-.65)/2.))[:,None]
            position[:,:,2] -= pulse[:,None]*ARMS[:,0]*pitch
            position[:,:,:2] += args.spread*pulse[:,None,None]*ARMS[None,:,:2]
            position[:,0:4,2] -= args.cushion*np.exp(-.5*((relative-.22)/.24)**2)[:,None]
            position -= start
            position[:,:,2] -= .46
            position[:,:,2] += .46*smooth((clock+3.)/3.)[:,None]
            position[:,:,:2] += .12*path[:,2,None,:2]
            command = derivatives(position)
            command[:,2,:,:2] += .18*gaussian_filter1d(np.gradient(command[:,2,:,:2],DT,axis=0),6,axis=0)-.2*command[:,1,:,:2]+.8*path[:,2,None,:2]
            if args.variant and getattr(args,'intercept',None):
                shift,lift,tilt,begin,duration,offset = args.intercept
                load = smooth((relative-begin)/duration)*smooth((1.85-relative)/1.15)
                command[:,:,:,2] += derivatives(load)[:,:,None]*(lift+tilt*ARMS[:,0])
                command[:,:,:,2] += derivatives(smooth((relative+1.6)/.9)*offset)[:,:,None]
                command[:,:,:,0] += derivatives(load)[:,:,None]*shift
                if args.variant>=2:
                    yield_motion = smooth((relative-.0082)/.4391)*smooth((1.7-relative)/.85)
                    command[:,:,:,0] += derivatives(yield_motion)[:,:,None]*(-.025-.024*ARMS[:,0])
                    command[:,:,:,2] -= derivatives(yield_motion)[:,:,None]*.023
            if speed>=4.5:
                centers = np.array([1.3,2.,2.7,3.4,4.1])
                brake = np.exp(-.5*((relative[:,None]-centers)/.42)**2)@np.array([.034,-.345,.102,.024,.116])
                if getattr(args,'brake_filter',0.):
                    brake = gaussian_filter1d(brake,args.brake_filter/DT)
                command[:,:,:,0] += derivatives(brake*smooth((relative-.4)/.6))[:,:,None]
            reference = path.copy()
            reference[:,:,2] += derivatives(.25*smooth((clock+3.)/3.)*smooth((2.65-relative)/2.))
            force = np.repeat((reference[:,2]+[0,0,9.81])[:,None,:],4,axis=1)*.15
            normal = np.tile([0.,0.,1.],(len(clock),1))
            packets.append((command,reference,force,normal))
    finally:
        solver.close()
    return [np.stack(items,axis=1) for items in zip(*packets)],mid
