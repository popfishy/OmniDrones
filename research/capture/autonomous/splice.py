"""CPU-only, load-aware continuation of a live four-carrier reference."""

from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d,map_coordinates

from omni_drones.planning.net_minco import ARMS
from omni_drones.planning.net_search import ConfigurationSearch,gap_grid,grid_path
from research.capture.stage7.reference import DT,derivatives,smooth
from .forest import BOUNDS,MARGIN
from research.common.runtime import read
from .routes import PREVIOUS
from .transport import norm,shape_path,timed_reference,compensate


@lru_cache(1)
def response():
    return dict(read(PREVIOUS/'impulse.json'),brake_preview=True)


@lru_cache(12)
def field_for(columns,angle,span,bounds):
    return gap_grid(columns,bounds,.125,angle,np.full(2,.93-.30*(1.25-span)))


def valid_goal(check,goal):
    return (goal.shape==(3,) and np.isfinite(goal).all() and 2.8<=goal[2]<=4.5
            and any(check.gap(goal[:2],angle,np.full(2,.84))>.025 for angle in (0.,np.pi/4)))


def rotated(heading,spans):
    rotation = np.stack([np.cos(heading),np.sin(heading),-np.sin(heading),np.cos(heading)],-1).reshape(-1,2,2)
    return (spans[:,None,:]/2*ARMS[None,:,:2])@rotation


def clearance(check,positions,heading,spans,envelope=None):
    margin = np.inf
    half = .93-.30*(1.25-spans) if envelope is None else envelope(spans)
    radius = 1.32 if envelope is None else norm(half).max()
    stroke = norm(np.diff(positions,axis=0))+radius*abs(np.diff(heading))+norm(np.diff(half,axis=0))
    distance = np.r_[0.,stroke.cumsum()]
    index = 0
    while index<len(positions):
        gap = check.gap(positions[index],heading[index],half[index])
        if gap<=.002:
            return gap-.002
        if index==len(positions)-1:
            return min(margin,gap-.002)
        end = max(index+1,int(distance.searchsorted(distance[index]+gap*.65))-1)
        end = min(end,len(positions)-1)
        margin = min(margin,gap-.002-(distance[end]-distance[index]))
        if margin<=0.:
            return margin
        index = end


def brake(old,speed):
    path,drive,moving,heading,force,spans = old
    count = max(200,round((1.1+speed*.95)/DT))
    clock = np.arange(count+1)/count
    fraction = 1.-smooth(clock)
    samples = np.r_[0.,np.cumsum((fraction[1:]+fraction[:-1])/2)].clip(max=len(path)-1)
    def at(values):
        return np.stack([np.interp(samples,np.arange(len(values)),axis) for axis in values.T],1)
    position = at(path[:,0])
    return position,at(heading[:,None])[:,0],at(spans)


def leg(columns,anchor,goal,yaw,speed,span,local,refine=False,repeated=False,bounds=BOUNDS):
    distance = norm(goal[:2]-anchor[:2])
    if distance<.15:
        ticks = np.arange(376)
        return smooth(ticks[:,None]/375)*(goal-anchor),np.zeros((376,4,3))
    field = field_for(columns,yaw,span,tuple(bounds))
    if local:
        route = np.linspace(anchor[:2],goal[:2],int(distance/.05)+3)
        gap = map_coordinates(field,((route+bounds)/.125).T,order=1,cval=-1.)
        if gap.min()<.08:
            raise ValueError('blocked')
    else:
        route = grid_path(field-.015,anchor[:2],goal[:2],.125,.07)
        if len(route)<2:
            raise ValueError('no_path')
        route[[0,-1]] = anchor[:2],goal[:2]
    points = shape_path(route,field,.125,refine)
    gap = map_coordinates(field,((points+bounds)/.125).T,order=1,cval=-1.)
    pace = (.65,.85,1.3) if repeated else None
    path,bias = timed_reference(points,np.clip(1.45+2.5*gap,1.,speed),speed,shaping=.18,pace=pace)
    duration = max(len(path),round(3.5*abs(goal[2]-anchor[2])/DT),125)
    ticks = np.arange(duration+100)
    indices = ticks.clip(max=len(path)-1)
    position = path[indices,0].copy()
    position[:,:2] -= anchor[:2]
    position[:,2] = (goal[2]-anchor[2])*smooth(ticks/duration)
    position[-1] = goal-anchor
    return position,bias[indices]


def compensated_drive(path,carriers):
    command = derivatives(carriers)
    preview = gaussian_filter1d(path[:,2,:2],.22/DT,axis=0)
    command[:,0,:,:2] += .12*preview[:,None]
    command[:,1,:,:2] += .12*np.gradient(preview,DT,axis=0)[:,None]
    command[:,2,:,:2] = gaussian_filter1d(command[:,2,:,:2],.1/DT,axis=0)
    command[:,2,:,:2] += .8*preview[:,None]-.2*command[:,1,:,:2]+.18*np.gradient(preview,DT,axis=0)[:,None]
    compensate((path,command),response())
    return command


def combine(old,braking,leg_result,origin,yaw,span,overlap,offset,mass,side=0.):
    position,heading,spans = braking
    travel,bias = leg_result
    begin = len(position)-overlap
    ticks = np.arange(begin+len(travel)+125)
    before = ticks.clip(max=len(position)-1)
    after = (ticks-begin).clip(0,len(travel)-1)
    center = position[before]+travel[after]
    if (overlap>=125 or side) and norm(old[0][0,1])>.5 and norm(travel[-1])>.15:
        prefix = center[0]+np.arange(-275,0)[:,None]*DT*old[0][0,1]
        rounded = gaussian_filter1d(np.vstack((prefix,center)),(.45 if side else .32)/DT,axis=0,mode='nearest')[275:]
        window = smooth((ticks-30)/125)*smooth((len(position)+250-ticks)/125)
        center += window[:,None]*(rounded-center)
        if side:
            velocity = np.gradient(center[:len(position)+60,:2],DT,axis=0)
            slow = norm(velocity).argmin()
            incoming = velocity[max(0,slow-90)]
            lateral = np.array([-incoming[1],incoming[0]])/max(.1,norm(incoming))
            time = (ticks-slow)*DT
            turn = time*np.exp(-.5*(time/.62)**2)*smooth(ticks/140.)*smooth((len(ticks)-1-ticks)/140.)
            center[:,:2] += side*turn[:,None]*lateral
    duration = max(len(position)-16,1.875*np.max(abs(span-spans[-1]))/(.18*DT),1.875*abs(yaw-heading[-1])/(.5*DT))
    phase = smooth((ticks-16)/duration)
    angles = heading[before]+phase*(yaw-heading[-1])
    widths = spans[before]+phase[:,None]*(span-spans[-1])
    if abs(np.diff(widths,axis=0)).max()>.20001*DT or abs(np.diff(angles)).max()>.6*DT:
        raise ValueError('configuration_rate')
    path = derivatives(center)
    blend = smooth((ticks-1)/80)
    prefix = min(len(old[0]),82)
    path[:prefix] = old[0][:prefix]+blend[:prefix,None,None]*(path[:prefix]-old[0][:prefix])
    if norm(path[:,2]).max()>2.6 or norm(path[:,1]).max()>3.65:
        raise ValueError('acceleration')
    arms = rotated(angles,widths)
    initial = rotated(np.array([origin[3]]),np.full((1,2),1.25))[0]
    carriers = np.repeat(path[:,0,None],4,1)
    carriers[:,:,:2] += arms-initial
    command = compensated_drive(path,carriers)
    force = .15*(path[:,2,None]+[0.,0.,9.81])+bias[after]
    force[:,:,2] += (mass*9.81*(arms@offset)).clip(-.15,.15)
    for result,start in ((force,old[4]),(command,old[1])):
        weight = blend[:prefix].reshape((-1,)+(1,)*(result.ndim-1))
        result[:prefix] = start[:prefix]+weight*(result[:prefix]-start[:prefix])
    if norm(force).max()*7/6>2.5 or norm(np.diff(force,axis=0)).max()*7/6>18.*DT or norm(command[:,2]).max()>6.:
        raise ValueError('force_or_command')
    if not all(np.isfinite(array).all() for array in (path,command,force,angles,widths)):
        raise ValueError('invalid')
    return path,command,norm(path[:,1])>.01,angles,force,widths


def replan(columns,origin,old,goal,mass,offset,hold=False,repeated=False,bounds=BOUNDS):
    started = perf_counter()
    check = ConfigurationSearch(columns,[[1.52,1.52]],MARGIN,bounds)
    speed = float(norm(old[0][0,1]))
    braking = brake(old,speed)
    anchor = braking[0][-1]+origin[:3]
    yaw = braking[1][-1]
    if hold:
        goal = anchor
    elif not valid_goal(check,goal):
        return None,dict(status='invalid_goal')
    cap = float(np.clip(2.25-2.*(mass-.15)-norm(offset),1.45,2.25))
    if repeated:
        cap = min(cap,1.3)
    reason = 'no_path'
    candidates = [(True,1.25,0),(False,1.25,0),(False,1.10,0),(False,.95,0)]
    candidates.extend((False,.95,delta) for delta in (1,-1,2,-2,3,-3))
    for local,span,delta in candidates:
        angle = yaw if hold else (round(yaw/(np.pi/24))+delta)*np.pi/24
        if hold:
            span = braking[2][-1]
        try:
            leg_result = leg(columns,anchor,goal,angle,cap,span,local,not hold and span==.95,repeated,bounds)
        except ValueError as error:
            reason = str(error)
            continue
        moving = speed>.5 and not hold and norm(leg_result[0][-1])>.15
        overlaps = [min(275,len(braking[0])-50),190,150] if moving else []
        best = None
        viable = []
        def options():
            for value in dict.fromkeys([*overlaps,min(190,len(braking[0])//2),65,1]):
                if value<=len(braking[0])-50:
                    yield value,0.
            for value in viable[:2]:
                yield value,.68
                yield value,-.68
        for overlap,side in options():
            try:
                result = combine(old,braking,leg_result,origin,angle,span,overlap,offset,mass,side)
            except ValueError as error:
                reason = str(error)
                continue
            margin = clearance(check,result[0][:,0,:2]+origin[:2],result[3],result[5])
            if margin<=0.:
                reason = 'sweep'
                continue
            minimum = float(norm(result[0][:len(braking[0])+60,1]).min())
            if best is None or minimum>best[0]:
                best = minimum,result,margin,overlap,side
            if not overlaps or minimum>=.55:
                break
            if not side:
                viable.append(overlap)
        if best is not None:
            minimum,result,margin,overlap,side = best
            return result,dict(status='ready',kind='local' if local else 'global',margin=float(margin),
                               turn_speed=side,minimum_reference_speed=minimum,overlap_s=overlap*DT,
                               goal=goal.tolist(),compute_s=perf_counter()-started)
        if hold:
            break
    return None,dict(status='infeasible',reason=reason,compute_s=perf_counter()-started)
