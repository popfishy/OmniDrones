"""Known-map joint path and formation planning, independent of scenario labels."""

from functools import lru_cache
from time import perf_counter

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d,map_coordinates
from scipy.spatial import cKDTree

from omni_drones.planning.net_joint import JointForest,formation_motion,net_force
from omni_drones.planning.net_minco import Solver,sample
from omni_drones.planning.net_search import ConfigurationSearch,gap_grid
from research.capture.stage7.reference import DT,smooth
from research.capture.stage8.plans import BINARY
from .forest import MARGIN
from .known import formation_route,BOUNDS
from .splice import clearance,rotated,response
from .transport import norm,schedule,shape_path,stations,compensate
from .morph import SPAN_LIMITS,envelope,guide_morph


def local_layers(columns,fields,step):
    angles = np.unique(np.round(np.asarray(columns)[:,4],5))
    candidates = [angle for angle in angles if .17<abs(angle)<.8 and np.count_nonzero(np.isclose(columns[:,4],angle,atol=1.e-5))>=3]
    poses = [[0.,.95,.95]]
    gap = fields[1].copy()
    label = np.zeros_like(gap,dtype=int)
    for angle in candidates:
        for size in ([.95,1.10],[1.10,.95]):
            half = .93+.30*(np.array(size)-1.25)
            oriented = gap_grid(columns,BOUNDS,step,angle,half)-.02
            better = (gap<.08)&(oriented>gap+.01)
            label[better] = len(poses)
            gap[better] = oriented[better]
            poses.append([angle,*size])
    return gap,label,np.array(poses)


def guide(columns,start,goal,initial,pace,fixed,refine):
    check = ConfigurationSearch(columns,[[1.52,1.52]],MARGIN,BOUNDS)
    straight = np.linspace(start,goal,max(4,int(norm(np.subtract(goal,start))/.1)+1))
    if all(check.gap(point,0.,np.full(2,.93))>.12 for point in straight):
        route = np.column_stack((straight,np.tile([0.,1.25,1.25],(len(straight),1))))
    else:
        route = formation_route(columns,start,goal,True,fixed)
    angle = route[np.argmax(abs(route[:,2])),2]
    aligned = round(initial/(np.pi/2))*np.pi/2
    step = .05 if refine else .1
    field = gap_grid(columns,BOUNDS,step,angle,np.full(2,.93 if fixed else .84))
    points = stations(shape_path(route[:,:2],field,step,refine),.66 if refine else .94)
    gaps = map_coordinates(field,((points+BOUNDS)/step).T,order=1,cval=-1.)
    limits = np.clip(1.75+3.*gaps,1.,pace)
    times = schedule(points,limits,pace,pace=(1.45,1.55))
    nearest = cKDTree(route[:,:2]).query(points)[1]
    poses = route[nearest,2:].copy()
    if angle:
        selection = np.flatnonzero(route[:,2]!=0.)
        middle = route[selection[len(selection)//2],:2]
        cross = np.array([np.cos(angle),np.sin(angle)])
        axes = np.stack((cross,[-cross[1],cross[0]]))
        local_columns = columns.copy()
        local_columns[:,:2] = (columns[:,:2]-middle)@axes.T
        local_columns[:,4] -= angle
        search = ConfigurationSearch(local_columns,[[1.34,1.43],[1.43,1.34],[1.52,1.52]],MARGIN,(5.,5.),.1,np.pi/12)
        grid = np.indices((101,101)).transpose(1,2,0)
        states = search.search((0,-32,0,2),(0,32,0,2),3000,norm(grid-[50,82])*.1)
        if not states:
            raise ValueError('local_search')
        local = np.array(states)
        chosen = local[cKDTree(local[:,:2]*.1).query((points-middle)@axes.T)[1]]
        poses[:,0] = (chosen[:,2]*search.angle_step+np.pi/2)%np.pi-np.pi/2+angle
        poses[:,0] *= smooth((7.-abs((points-middle)@axes[1]))/4.)
        poses[:,1:] = np.array([[.95,1.10],[1.10,.95],[1.25,1.25]])[chosen[:,3]]
    elif not fixed:
        poses[gaps<.20,1:] = .95
    if round(aligned/(np.pi/2))%2:
        poses[:,1:] = poses[:,1:][:,::-1]
    poses[:,0] += aligned
    poses[[0,-1]] = [[initial,1.25,1.25],[aligned,1.25,1.25]]
    if fixed:
        poses[:] = poses[0]
    else:
        poses[:,0] += (initial-aligned)*(1.-smooth(times/1.35))
        poses[0,0] = initial
        for values,clock in ((poses,times),(poses[::-1],-times[::-1])):
            for index in range(1,len(clock)-1):
                travel = (clock[index]-clock[index-1])*.14
                values[index,1:] = np.minimum(values[index,1:],values[index-1,1:]+travel)
    return points,times,limits,poses


@lru_cache(3)
def obstacle_field(columns):
    return gap_grid(np.asarray(columns),BOUNDS,.05,0.,np.zeros(2))


def solve_leg(columns,start,goal,initial,pace,fixed=False,iterations=60,refine=False,start_span=None,morph=False,timing=None):
    started = perf_counter()
    if morph:
        points,times,limits,profile = guide_morph(columns,start,goal,initial,pace,BOUNDS,fixed,refine,start_span)
    else:
        points,times,limits,profile = guide(columns,start,goal,initial,pace,fixed,refine)
    if start_span is not None and not morph:
        profile[:,1:] = np.minimum(profile[:,1:],start_span+times[:,None]*.14)
        profile[0,1:] = start_span
    guided = perf_counter()
    field = obstacle_field(tuple(map(tuple,columns)))
    prepared = perf_counter()
    seed = CubicSpline(times,points,bc_type='clamped')
    states = np.zeros((len(times),3,15))
    for order in range(3):
        states[:,order,:2] = seed(times,order)
    states[[0,-1],1:] = 0.
    solver = Solver(BINARY)
    try:
        problem = JointForest(solver,times,states,limits,field,profile,fixed,morph)
        problem.settle = not fixed and start_span is None and times[-1]>4.
        duration,states = problem.solve(iterations)
        coeff = solver.forward(duration,states)
        solver.send([0])
    finally:
        solver.close()
    times = np.r_[0.,duration.cumsum()]
    def evaluate(clock):
        values = sample(coeff,duration,clock)
        indices = np.searchsorted(times[1:-1],clock)
        phase = (clock-times[indices])/duration[indices]
        shape = problem.motion(*map(torch.as_tensor,(duration,problem.profile,phase,indices)))
        return values,shape
    clock = np.linspace(0.,times[-1],int(times[-1]/DT)+2)
    values,shape = evaluate(clock)
    rate = shape[1].numpy()
    scale = max(1.,norm(values[:,1,:3]).max()/(pace*1.04),np.sqrt(norm(values[:,2,:3]).max()/2.55),
                np.cbrt(norm(np.diff(values[:,2,:3],axis=0)).max()/(15.*np.diff(clock)[0])),
                abs(rate[:,0]).max()/.58,abs(rate[:,1:]).max()/.195)
    if start_span is not None:
        scale *= 1.14
    ticks = int(np.ceil(times[-1]*scale/DT))
    scale = ticks*DT/times[-1]
    values,shape = evaluate(np.linspace(0.,times[-1],ticks+1))
    path = values[:,:,:3]/np.array([1.,scale,scale**2])[None,:,None]
    profile = shape[0].numpy()
    begin = int(problem.settle)
    curve = CubicSpline(times[begin:],problem.profile[begin:,1:],bc_type='clamped')
    for axis,roots in enumerate(curve.derivative().roots(extrapolate=False)):
        extrema = curve(np.r_[times[begin:],roots[np.isfinite(roots)]])[:,axis]
        minimum,maximum = problem.span_limits
        if extrema.min()<minimum-1.e-8 or extrema.max()>maximum+1.e-8:
            raise ValueError('spline_bounds')
    motion = np.stack([value.numpy()/scale**order for order,value in enumerate(formation_motion(*shape))],1)
    if timing is not None:
        timing.update(guide_ms=1000*(guided-started),esdf_ms=1000*(prepared-guided),
                      minco_ms=1000*(perf_counter()-prepared))
    return path,values[:,0,3:].reshape(-1,4,3),profile,motion,scale


def guarded_preview(center,arms,preview,columns):
    indices = np.arange(0,len(center),5)
    points = center[indices,None,:]+.81*arms[indices]+.14*preview[indices]
    columns = np.asarray(columns)
    extent = (abs(np.cos(columns[:,4:]))*columns[:,2:4]+abs(np.sin(columns[:,4:]))*columns[:,[3,2]])
    circles = columns[:,3]==0.
    extent[circles] = 0.
    delta = points[:,:,None]-columns[:,:2]
    gap = norm((abs(delta)-extent-.26).clip(min=0.))-columns[:,2]*circles
    deficit = (.15-gap).clip(0.,.085)
    direction = -preview[indices]/np.maximum(norm(preview[indices]),.01)[...,None]
    approach = (delta*direction[:, :,None]).sum(-1)>0.
    risk = (deficit*approach).max((1,2))
    displacement = direction[:,0]*risk[:,None]*smooth((norm(preview[indices,0])-.6)/.6)[:,None]
    correction = gaussian_filter1d(2.6*displacement,.18/(5*DT),axis=0)
    correction *= .075/np.maximum(norm(correction),.075)[:,None]
    clock = np.arange(len(center))
    weight = smooth(clock*DT/.8)*smooth((clock[-1]-clock)*DT/.8)
    return np.stack([np.interp(clock,indices,axis) for axis in correction.T],1)*weight[:,None]


def drive_for(path,motion,columns=None,origin=None):
    command = np.repeat(path[:,:,None],4,axis=2)
    command[...,:2] += motion
    command[:,0,:,:2] -= motion[0,0]
    preview = gaussian_filter1d(path[:,2,None,:2],.22/DT,axis=0)
    rate = np.gradient(preview,DT,axis=0)
    command[:,0,:,:2] += .12*preview
    command[:,1,:,:2] += .12*rate
    if columns is not None:
        correction = guarded_preview(path[:,0,:2]+origin,motion[:,0],preview,columns)
        command[:,0,:,:2] += correction[:,None]
        command[:,1,:,:2] += np.gradient(correction,DT,axis=0)[:,None]
    command[:,2,:,:2] += .8*preview-.2*command[:,1,:,:2]+.18*rate
    compensate((path,command),response())
    return command


def capture_feed(command):
    duration = min(len(command),round(3.4/DT))
    clock = np.arange(duration)*DT
    grid = np.arange(0,duration,45)
    if grid[-1]!=duration-1:
        grid = np.r_[grid,duration-1]
    basis = CubicSpline(clock[grid],np.eye(len(grid)))(clock)
    acceleration = command[:duration,2].reshape(duration,-1)
    curvature = np.diff(np.eye(len(grid)),2,axis=0)
    target = np.linalg.solve(basis.T@basis+2.*curvature.T@curvature,basis.T@acceleration)
    blend = smooth(clock/.18)*smooth((clock[-1]-clock)/.42)
    result = command.copy()
    result[:duration,2] += (blend[:,None]*(basis@target-acceleration)).reshape(duration,4,3)
    return result


def join_joint(plan,columns,goal,pace,fixed,morph=False):
    started = perf_counter()
    for refine in (False,True):
        try:
            return construct(plan,columns,goal,pace,fixed,started,refine,morph)
        except ValueError as error:
            if refine or str(error) in ('no_path','invalid_endpoint','horizon','local_search'):
                raise


def construct(plan,columns,goal,pace,fixed,started,refine,morph=False):
    base = plan['reference']
    start = base[-1,0].copy()
    initial = plan['forest_yaw']
    begin = plan['forest_entry']+16
    accelerated = plan.get('accelerated_intercept',False)
    if accelerated:
        pace = min(pace,2.35)
    timing = {}
    travel,bias,profile,motion,scale = solve_leg(columns,start[:2],goal[:2],initial,pace,fixed,
                                               iterations=100 if refine else 60,refine=refine,morph=morph,timing=timing)
    checking = perf_counter()
    lead = 80
    if plan.get('dynamic_intercept'):
        check = ConfigurationSearch(columns,[[1.52,1.52]],MARGIN,BOUNDS)
        scores = []
        for delay in (55,80,105,130,155,180,230,280):
            if begin+delay+len(travel)+375>len(base):
                continue
            lookup = (np.arange(delay+len(travel))-delay).clip(min=0)
            centers = travel[lookup,0,:2]+base[begin:begin+len(lookup),0,:2]-start[:2]
            margin = clearance(check,centers,profile[lookup,0],profile[lookup,1:],envelope if morph else None)
            velocity = travel[lookup,1]+base[begin:begin+len(lookup),1]
            acceleration = travel[lookup,2]+base[begin:begin+len(lookup),2]
            minimum = norm(velocity[:600,:2]).min()
            lateral = norm(acceleration[:480,:2]).max()
            if margin>0.:
                score = -abs(delay-80) if morph or accelerated else min(1.,minimum)+min(.02,margin)-.01*lateral
                scores.append((score,-delay))
                if delay==80 and (morph or accelerated):
                    break
        if scores:
            lead = -max(scores)[1]
    timing['lead_ms'] = 1000*(perf_counter()-checking)
    if begin+lead+len(travel)+375>len(base):
        raise ValueError('horizon')
    ticks = np.arange(len(base)-begin)
    indices = (ticks-lead).clip(0,len(travel)-1)
    travel[:,0,:2] -= start[:2]
    extension = drive_for(travel,motion,columns,start[:2])[indices]
    if fixed and morph:
        change = rotated(profile[indices,0],profile[indices,1:])-rotated(np.array([initial]),np.full((1,2),1.25))
        extension[..., :2] += derivatives(change*smooth((ticks*DT-2.)/3.5)[:,None,None])
    extension *= smooth(ticks[:,None,None,None]*DT/.8)
    drive = capture_feed(plan['command'][begin:]+extension)
    path = travel[indices]+base[begin:]
    heading,spans = profile[indices,0],profile[indices,1:]
    force = net_force(path[:,2]+[0.,0.,9.81],bias[indices])
    check = ConfigurationSearch(columns,[[1.52,1.52]],MARGIN,BOUNDS)
    margin = clearance(check,path[:,0,:2],heading,spans,envelope if morph else None)
    if not all(np.isfinite(array).all() for array in (drive,path,profile,force)) or margin<=0. or norm(path[-1,0]-goal)>.025:
        raise ValueError('unsafe_join')
    if abs(np.diff(spans,axis=0)).max()>.2*DT or abs(np.diff(heading)).max()>.6*DT:
        raise ValueError('formation_rate')
    if norm(drive[:,2]).max()>6. or norm(path[:,2]).max()>4.5:
        raise ValueError('bridge_acceleration')
    if norm(force).max()*7/6>2.5 or norm(np.diff(force,axis=0)).max()*7/6>18.*DT:
        raise ValueError('allocation')
    base[begin:] = path
    plan['command'][begin:] = drive
    plan['force'][begin:] = force
    plan.update(forest_margin=float(margin),forest_check=check,forest_bridge=begin,morph=morph,arrival_tick=begin+lead+len(travel)-1,
                forest_heading=np.r_[np.full(begin,initial),heading],joint=True,
                forest_spans=np.vstack((np.full((begin,2),1.25),spans)))
    return dict(**timing,elapsed_ms=1000.*(perf_counter()-started),margin=float(margin),dilation=float(scale),lead_s=lead*DT,
                peak=float(norm(travel[:,1]).max()),duration_s=(lead+len(travel))*DT,span_min=float(spans.min()),
                span_rate=float(abs(np.diff(spans,axis=0)).max()/DT))


def rolling_turn(path,window,side):
    from research.capture.stage7.reference import derivatives
    speed = norm(path[:window,1,:2])
    slow = int(speed.argmin())
    incoming = path[max(0,slow-90),1,:2]
    lateral = np.array([-incoming[1],incoming[0]])/max(.1,norm(incoming))
    ticks = np.arange(len(path))
    clock = (ticks-slow)*DT
    pulse = clock*np.exp(-.5*(clock/1.05)**2)*smooth((ticks-4)/165.)*smooth((ticks[-1]-ticks-4)/165.)
    result = path.copy()
    result[:,:,:2] += derivatives(side*pulse[:,None]*lateral)
    return result


def redirect(requested,columns,origin,old,goal,mass,offset,morph=False):
    from .splice import brake
    from research.capture.stage7.reference import derivatives
    prefix = 0
    if old[5][0].min()<1. and not morph:
        expanded = np.flatnonzero(old[5][:251].min(1)>=1.15)
        if len(expanded):
            prefix = int(expanded[0])
    committed_prefix = tuple(array[:prefix] for array in old)
    old = tuple(array[prefix:] for array in old)
    speed = norm(old[0][0,1])
    position,heading,spans = brake(old,speed)
    anchor = position[-1]
    try:
        if abs(goal[2]-anchor[2])>.025 or norm(goal[:2]-anchor[:2])<.3:
            raise ValueError('planar_target')
        pace = np.clip(2.45-mass-norm(offset),1.5,1.6 if morph else 2.3)
        travel,bias,pose,motion,scale = solve_leg(np.asarray(columns),anchor[:2],goal[:2],heading[-1],pace,
                                                iterations=18 if morph else 26,start_span=spans[-1],morph=morph)
        check = ConfigurationSearch(columns,[[1.52,1.52]],MARGIN,BOUNDS)
        best = None
        candidates = [(overlap,0.) for overlap in dict.fromkeys((min(len(position)-85,310),260,225,175,125,90,50,1))]
        for overlap,side in candidates:
            begin = max(85,len(position)-overlap)
            ticks = np.arange(begin+len(travel)+100)
            before = ticks.clip(max=len(position)-1)
            after = (ticks-begin).clip(0,len(travel)-1)
            delta = travel[after].copy()
            delta[:,0,:2] -= anchor[:2]
            path = derivatives(position[before])+delta
            if side:
                path = rolling_turn(path,len(position)+60,side)
            angles = heading[before]+pose[after,0]-heading[-1]
            sizes = spans[before]+pose[after,1:]-spans[-1]
            arms = rotated(angles,sizes)
            initial = rotated(np.array([origin[3]]),np.full((1,2),1.25))[0]
            command = drive_for(path,derivatives(arms),columns if morph else None,np.zeros(2) if morph else None)
            command[:,0,:,:2] += arms[0]-initial
            force = net_force(path[:,2]+[0.,0.,9.81],bias[after])
            blend = smooth((ticks[:81]-1)/79.)
            for array,committed in zip((path,command,force),(old[0],old[1],old[4])):
                weight = blend.reshape((-1,)+(1,)*(array.ndim-1))
                array[:81] = committed[:81]+weight*(array[:81]-committed[:81])
            if not all(np.isfinite(array).all() for array in (path,command,force,angles,sizes)):
                continue
            if norm(path[:,2]).max()>2.6 or norm(command[:,2]).max()>6. or norm(path[:,1]).max()>3.65:
                continue
            if norm(force).max()*7/6>2.5 or norm(np.diff(force,axis=0)).max()*7/6>18.*DT:
                continue
            lower,upper = SPAN_LIMITS if morph else (.95,1.25)
            if sizes.min()<lower-1.e-8 or sizes.max()>upper+1.e-8:
                continue
            if abs(np.diff(sizes,axis=0)).max()>.2*DT or abs(np.diff(angles)).max()>.6*DT:
                continue
            gap = clearance(check,path[:,0,:2],angles,sizes,envelope if morph else None)
            if gap>0.:
                result = path,command,norm(path[:,1])>.01,angles,force,sizes
                minimum = float(norm(path[:len(position)+60,1]).min())
                if best is None or minimum>best[1]['minimum_reference_speed']:
                    best = result,dict(status='ready',goal=goal.tolist(),kind='joint',margin=float(gap),
                                       overlap_s=(len(position)-begin)*DT,minimum_reference_speed=minimum,turn=side)
                if not side and minimum<.7 and 90<=overlap<=175:
                    candidates.extend([(overlap,.78),(overlap,-.78),(overlap,.48),(overlap,-.48)])
                if minimum>=.8:
                    break
        if best is not None:
            result,stats = best
            if prefix:
                result = tuple(np.concatenate((front,back)) for front,back in zip(committed_prefix,result))
            stats.update(wall_s=perf_counter()-requested,exit_prefix=prefix)
            return result,stats
        raise ValueError('suffix_guard')
    except ValueError as error:
        return None,dict(status='infeasible',reason=str(error),wall_s=perf_counter()-requested)
