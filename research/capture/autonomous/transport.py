"""Endpoint-only routes in the known forest, independent of pickup and payload labels."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_triangular
from scipy.ndimage import gaussian_filter1d, map_coordinates, minimum_filter1d
from scipy.optimize import minimize
from scipy.signal import fftconvolve
from scipy.sparse.csgraph import dijkstra

from omni_drones.planning.net_minco import ARMS,Solver,ForestProblem
from omni_drones.planning.net_search import ANGLE,ConfigurationSearch,STEP,gap_grid,grid_graph,grid_path
from research.capture.stage7.reference import DT,curve,derivatives,smooth
from research.capture.stage8.plans import BINARY
from research.common.runtime import read,save_csv,write
from .forest import BOUNDS,MARGIN,blocked_map


def norm(values):
    return np.linalg.norm(values,axis=-1)


def stations(points,spacing):
    arc = np.r_[0.,norm(np.diff(points,axis=0)).cumsum()]
    distance = np.linspace(0.,arc[-1],max(4,int(np.ceil(arc[-1]/spacing))+1))
    return np.stack([np.interp(distance,arc,column) for column in points.T],1)


def candidates(columns,start,goal,adaptive,angle):
    options = []
    for width in ([1.25,1.15,1.05,.95] if adaptive else [1.25]):
        half = .93-.30*(1.25-width)
        grid = gap_grid(columns,BOUNDS,STEP,angle,np.full(2,half))
        route = grid_path(grid-.04,start,goal,STEP,.065)
        if not len(route):
            fine = gap_grid(columns,BOUNDS,STEP/2,angle,np.full(2,half))
            route = grid_path(fine-.015,start,goal,STEP/2,.045)
        if not len(route):
            continue
        length = norm(np.diff(route,axis=0)).sum()
        options.append((length+5*(1.25-width),width,route,angle))
    return sorted(options,key=lambda item:item[0])


def shape_path(points,field,step,refine=False,rapid=False):
    knots = stations(points,.36 if refine else .65)
    samples = np.linspace(0.,1.,len(knots)*6)
    basis = CubicSpline(np.linspace(0.,1.,len(knots)),np.eye(len(knots)))(samples)
    bend = np.diff(np.eye(len(knots)),2,axis=0)
    gradients = np.stack(np.gradient(field,step))
    origin = (np.array(field.shape)//2)*step
    initial = knots.copy()
    bend_cost,offset_cost = (12.,.008) if rapid else (5.,.04)
    def objective(vector):
        knots[1:-1] = vector.reshape(-1,2)
        query = ((basis@knots+origin)/step).T
        gap = map_coordinates(field,query,order=1,cval=-1.)
        grad = np.stack([map_coordinates(axis,query,order=1) for axis in gradients],1)
        violation = np.minimum(gap-.15,0.)
        curvature = bend@knots
        offset = knots-initial
        weight = 22. if refine else 3.
        loss = bend_cost*np.sum(curvature**2)+offset_cost*np.sum(offset**2)+weight*violation@violation
        derivative = 2*bend_cost*bend.T@curvature+2*offset_cost*offset+2.*weight*basis.T@(violation[:,None]*grad)
        return loss,derivative[1:-1].ravel()
    result = minimize(objective,initial[1:-1].ravel(),method='L-BFGS-B',jac=True,
                      bounds=[(value-.85,value+.85) for value in initial[1:-1].ravel()],options={'maxiter':150 if rapid else 75})
    knots[1:-1] = result.x.reshape(-1,2)
    return stations(basis@knots,.26 if refine else .48)


def schedule(points,limits,speed,rapid=False,sprint=False,pace=None):
    diff = np.diff(points,axis=0)
    lengths = norm(diff)
    direction = diff/lengths[:,None]
    curvature = norm(np.diff(direction,axis=0))/((lengths[:-1]+lengths[1:])/2)
    velocity = np.minimum(np.full(len(points),float(speed)),limits)
    longitudinal,lateral = (1.94,2.12) if rapid else (1.3,1.65)
    if sprint:
        longitudinal,lateral = 2.1,2.1
    if pace is not None:
        longitudinal,lateral = pace[0],pace[1]
    velocity[1:-1] = np.minimum(velocity[1:-1],np.sqrt(lateral/np.maximum(.01,curvature)))
    velocity[[0,-1]] = 0.
    for values,steps in ((velocity,lengths),(velocity[::-1],lengths[::-1])):
        for index,distance in enumerate(steps):
            values[index+1] = min(values[index+1],np.sqrt(values[index]**2+2*longitudinal*distance))
    durations = 2*lengths/(velocity[:-1]+velocity[1:])
    times = np.r_[0.,durations.cumsum()]
    return times


def adapt_width(path,field,width,hold=.55,rate=.16,sigma=.28):
    gap = map_coordinates(field,((path[:,0,:2]+BOUNDS)/.125).T,order=1,cval=-1.)
    allowed = np.where(gap>.22,1.25,width)
    allowed = minimum_filter1d(allowed,2*round(hold/DT)+1,mode='nearest')
    profile = allowed.copy()
    for values in (profile,profile[::-1]):
        for index in range(1,len(values)):
            values[index] = min(values[index],values[index-1]+rate*DT)
    return gaussian_filter1d(profile,sigma/DT,mode='nearest')


def open_segment(path,clearance):
    velocity,acceleration = path[:,1],path[:,2]
    speed = norm(velocity)
    curvature = norm(np.cross(velocity,acceleration))/np.maximum(.01,speed**3)
    arc = np.r_[0.,norm(np.diff(path[:,0],axis=0)).cumsum()]
    usable = (speed>.5)&(curvature<=.16)&(clearance>=.05)
    edges = np.diff(np.r_[0,usable,0])
    starts,stops = np.flatnonzero(edges==1),np.flatnonzero(edges==-1)
    if not len(starts):
        return dict(open_start=0,open_stop=0,open_length=0.)
    lengths = arc[stops-1]-arc[starts]
    best = lengths.argmax()
    return dict(open_start=int(starts[best]),open_stop=int(stops[best]),open_length=float(lengths[best]))


def timed_reference(points,limits,speed,configuration=None,shaping=0.,rapid=False,sprint=False,pace=None):
    times = schedule(points,limits,speed,rapid,sprint,pace)
    seed = CubicSpline(times,points,bc_type='clamped')
    states = np.zeros((len(times),3,15))
    for order in range(3):
        states[:,order,:2] = seed(times,order)
    states[[0,-1],1:] = 0.
    solver = Solver(BINARY)
    try:
        if configuration is not None:
            problem = ForestProblem(solver,times,states,limits,*configuration)
            duration,states = problem.solve()
            times = np.r_[0.,duration.cumsum()]
        for _ in range(3):
            clock = np.arange(0.,times[-1]+DT,DT)
            solution = curve(solver,times,states,clock)
            path = solution[:,:,:3]
            executed = gaussian_filter1d(path,shaping/DT,axis=0,mode='nearest') if shaping else path
            factor = max(norm(executed[:,1]).max()/(speed*1.04),np.sqrt(norm(executed[:,2]).max()/2.55),
                         np.cbrt(norm(np.diff(executed[:,2],axis=0)).max()/DT/16.))
            if factor<=1.001:
                result = path,solution[:,0,3:].reshape(-1,4,3)
                if configuration is not None and problem.formation is not None:
                    profile = np.stack([np.interp(clock,times,axis) for axis in problem.profile.T],1)
                    return (*result,gaussian_filter1d(profile,.34/DT,axis=0,mode='nearest'))
                return result
            times *= factor*1.01
            states[:,1] /= factor*1.01
            states[:,2] /= (factor*1.01)**2
    finally:
        solver.close()
    raise ValueError('dynamics')


def configuration_route(columns,start,goal):
    for scale in (1.,.5):
        widths = (1.25,.95) if scale==1. else (1.25,1.15,1.05,.95)
        sizes = np.array([(east,north) for east in widths for north in widths])
        step = STEP*scale
        search = ConfigurationSearch(columns,1.52+.6*(sizes-1.25),MARGIN,BOUNDS,step,ANGLE*scale)
        endpoints = np.rint(np.array([start,goal])/step).astype(int)
        if not np.allclose(endpoints*step,[start,goal]):
            continue
        clearance = gap_grid(columns,BOUNDS,step,0.,np.zeros(2))-search.half.min()+step/2
        origin = np.array(clearance.shape)//2
        target = np.ravel_multi_index(endpoints[1]+origin,clearance.shape)
        remaining = dijkstra(grid_graph(clearance,step,0.),directed=False,indices=target).reshape(clearance.shape)
        if not np.isfinite(remaining[tuple(endpoints[0]+origin)]):
            continue
        states = search.search((*endpoints[0].tolist(),0,0),(*endpoints[1].tolist(),0,0),12000,remaining)
        if not states:
            continue
        reduced = [states[0]]
        index = 0
        while index<len(states)-1:
            last = index+1
            while last+1<len(states) and states[last+1][2:]==states[index][2:] and search.edge(states[index],states[last+1]):
                last += 1
            if not search.edge(states[index],states[last]):
                raise ValueError('swept_envelope')
            reduced.append(states[last])
            index = last
        route = np.array(reduced)
        angles = np.unwrap(route[:,2]*search.angle_step,period=np.pi)
        return np.column_stack((route[:,:2]*step,angles,sizes[route[:,3]]))
    raise ValueError('no_path')


def configuration_motion(route,speed):
    changes = np.diff(route,axis=0)
    distance = norm(changes[:,:2])
    duration = np.maximum(1.875*distance/speed,np.sqrt(6.*distance/1.35))
    duration = np.maximum(duration,1.875*np.abs(changes[:,2])/.4)
    duration = np.maximum(duration,1.875*np.abs(changes[:,3:]).max(1)/.16)
    counts = np.ceil(np.maximum(duration,1.5)/DT).astype(int)
    samples = [start+smooth(np.arange(count)[:,None]/count)*change for start,change,count in zip(route,changes,counts)]
    values = np.vstack([*samples,route[-1]])
    travel = derivatives(np.column_stack((values[:,:2],np.zeros(len(values)))))
    return travel,np.zeros((len(travel),4,3)),values[:,2:]


def make_reference(scene,speed,adaptive=True,shaping=0.,rapid=False,sprint=False,formation=None,pace=None,joint=False,
                   allow_stops=False):
    columns = np.asarray(scene['columns'])
    start,goal = np.asarray([scene['start'],scene['goal']])
    yaw = scene['yaw']
    def choices():
        for degrees in (0,45,15,-15,30,-30,7.5,-7.5,22.5,-22.5,37.5,-37.5):
            options = candidates(columns,start,goal,adaptive,np.deg2rad(degrees))
            for option in options:
                yield (*option,False)
            if options:
                yield (*options[-1],True)
        if adaptive and joint and allow_stops:
            yield (0.,1.25,configuration_route(columns,start,goal),0.,False)
    check = ConfigurationSearch(columns,[[1.52,1.52]],MARGIN,BOUNDS)
    reason = 'no_path'
    for _,width,route,angle,refine in choices():
        half = .93-.30*(1.25-width)
        fallback = route.shape[1]==5
        if not fallback:
            field = gap_grid(columns,BOUNDS,.125,angle,np.full(2,half))
            points = shape_path(route,field,.125,refine,rapid)
            gap = map_coordinates(field,((points+BOUNDS)/.125).T,order=1)
            base = 2.85 if rapid else 2.1 if speed>2. else 1.65
            if sprint:
                base = 3.25
            if pace is not None:
                base = pace[2]
            limits = np.clip(base+3.4*gap,1.,speed) if speed>1. else np.full(len(points),speed)
        try:
            if fallback:
                travel,bias,poses = configuration_motion(route,speed)
            elif joint:
                travel,bias,poses = timed_reference(points,limits,speed,(half,angle,field,width),shaping,rapid,sprint,pace)
            else:
                travel,bias = timed_reference(points,limits,speed,(half,angle,field) if speed>1. else None,shaping,rapid,sprint,pace)
        except ValueError as error:
            reason = str(error)
            continue
        turn = (angle+np.pi/4-yaw)%(np.pi/2)-np.pi/4
        variable = speed>1. and width<1.25
        formation = (.55,.16,.28) if formation is None else formation
        if joint:
            sizes = poses[:,1:]
        else:
            sizes = adapt_width(travel,field,width,*formation) if variable else np.full(len(travel),width)
        rate = .19 if joint else .2
        prepare = 5.+max(2.,abs(turn)*4.,1.875*(1.25-np.min(sizes[0]))/rate)
        begin = int(np.ceil(prepare/DT))
        end = begin+len(travel)-1
        settle = 1. if rapid else 2. if speed<=1. else 1.6
        if sprint:
            settle = .8
        expansion = 1.875*(1.25-np.min(sizes[-1]))/rate
        restore = int(np.ceil(max(settle,expansion)/DT))
        ticks = np.arange(end+1+restore+(150 if speed<=1. else 0))
        path = travel[np.clip(ticks-begin,0,len(travel)-1)].copy()
        support = 2.5 if sprint else 4.
        if shaping:
            path = gaussian_filter1d(path,shaping/DT,axis=0,mode='nearest',truncate=support)
            if norm(path[:,2]).max()>2.55 or norm(np.diff(path[:,2],axis=0)).max()>16.*DT:
                reason = 'dynamics'
                continue
        phase = smooth((ticks*DT-5.)/(begin*DT-5.))
        heading = yaw+turn*phase
        if joint:
            heading += (poses[(ticks-begin).clip(0,len(poses)-1),0]-angle)*phase
            phase = phase[:,None]
        size = 1.25-(1.25-sizes[(ticks-begin).clip(0,len(sizes)-1)])*phase
        expansion_phase = smooth((ticks-end)/restore)
        size = size+(1.25-size)*(expansion_phase[:,None] if joint else expansion_phase)
        if variable or joint:
            size = gaussian_filter1d(size,.16/DT,axis=0,mode='nearest')
        stride = 3
        samples = np.unique(np.r_[ticks[::stride],ticks[-1]])
        clearance = np.asarray([check.gap(pos,angle,np.full(2,.93-.30*(1.25-span))) for pos,angle,span in
                                zip(path[samples,0,:2],heading[samples],size[samples])])
        padding = .5*stride*DT*(norm(path[:,1]).max()+.9)
        lower = clearance.min()-padding
        if lower<=0 or abs(np.diff(size,axis=0)).max()>.20001*DT:
            reason = 'swept_envelope'
            continue
        path[:,0,:2] -= start
        rotation = np.stack([np.cos(heading),np.sin(heading),-np.sin(heading),np.cos(heading)],1).reshape(-1,2,2)
        spans = size if joint else np.repeat(size[:,None],2,axis=1)
        arms = (spans[:,None]/2*ARMS[None,:,:2])@rotation
        position = np.repeat(path[:,0,None],4,axis=1)
        position[:,:,:2] += arms-arms[0]
        command = derivatives(position)
        preview = gaussian_filter1d(path[:,2,:2],.22/DT,axis=0)
        command[:,0,:,:2] += .12*preview[:,None]
        command[:,1,:,:2] += .12*np.gradient(preview,DT,axis=0)[:,None]
        command[:,2,:,:2] = gaussian_filter1d(command[:,2,:,:2],.1/DT,axis=0)
        command[:,2,:,:2] += .8*preview[:,None]-.2*command[:,1,:,:2]
        command[:,2,:,:2] += .18*np.gradient(preview,DT,axis=0)[:,None]
        if norm(command[:,2]).max()>6.:
            reason = 'dynamics'
            continue
        first = begin-int(np.ceil(support*shaping/DT))
        moving = (ticks>=first)&(ticks<=end)
        actual = norm(path[:,1])
        reference = (path,command,moving,heading)
        if speed>1.:
            force = .15*(path[:,2,None]+[0.,0.,9.81])+np.zeros_like(command[:,0])
            force[begin:end+1] += bias-bias.mean(1,keepdims=True)
            if norm(force).max()*7/6>2.5 or norm(np.diff(force,axis=0)).max()*7/6>18.*DT:
                reason = 'dynamics'
                continue
            reference += (force,)
        if joint:
            reference += (spans,)
        segment = open_segment(path,np.interp(ticks,samples,clearance)-padding)
        return reference,dict(width=width,rotation=float(turn),margin=float(lower),configuration_search=fallback,**segment,
            span_change=float(np.ptp(size[moving])),formation_rate=float(abs(np.diff(size,axis=0)).max()/DT),
            length=float(norm(np.diff(path[:,0],axis=0)).sum()),peak=float(actual.max()),
            acceleration=float(norm(path[:,2]).max()),duration=float((end-first)*DT),
            speed=float(speed),reverse=int(np.any(np.diff(travel[:,0,:2],axis=0)@(goal-start)<-1e-5)))
    raise ValueError(reason)


def seat_height(nodes,half,sphere):
    import runpy
    import torch
    from omni_drones.planning.net_dynamics import EDGES
    contact = Path(__file__).resolve().parents[3]/'omni_drones/envs/transport/cube_grid_contact.py'
    seat = runpy.run_path(str(contact))['seat_on_segments']
    points = torch.as_tensor(nodes)[None]
    position,gap = seat(points,torch.as_tensor(EDGES),points.new_zeros(1,3),torch.eye(3,dtype=points.dtype)[None],
                        torch.as_tensor(half)[None,None],torch.tensor([[sphere]]),.012)
    if abs(float(gap))>.0002:
        raise ValueError('MSD seating did not converge')
    return float(position[0,2])


def forecast(root,scene,reference,cushion=1.4):
    from .screen import model
    from research.capture.stage8.scenarios import frame
    from research.transport.prediction import predict,projection
    from research.transport.seating import cushion_height
    from omni_drones.planning.net_dynamics import REST,CORNERS
    function,shape = model(root)
    drive = reference[1].copy()@frame(scene['yaw']).T
    clock = np.arange(len(drive))*DT
    rise = .09*smooth(clock/3.2)-.016*np.sin(np.pi*np.clip((clock-.16)/.85,0.,1.))**4
    drive[:,:,:,2] += derivatives(rise+cushion*cushion_height(clock))[:,:,None]
    initial = np.zeros(481)
    initial[:108] = shape.ravel()
    initial[216:228] = REST[CORNERS].ravel()
    carriers = REST[CORNERS]+[0.,0.,.975]
    initial[240:252] = carriers.ravel()
    initial[282] = 1.
    drive[:,0] += carriers
    commands = np.repeat(drive[1:].reshape(-1,1,36),4,axis=1)
    begin = np.flatnonzero(reference[2])[0]-1
    results = []
    for name,dimensions in [('cube',[.4,.4,.4]),('box',[.35,.45,.4]),('sphere',[.45]*3)]:
        initial[278] = seat_height(shape,np.array(dimensions)/2,name=='sphere')
        for mass in (.1,.2,.3):
            config = dict(mode='loaded',contact_model='smooth',attachment_profile='D',stiffness=80.,damping=.2,
                          payload_mass=mass,shape=name,dimensions=dimensions)
            output = predict(function,initial,commands,config,False,projection(np.empty((108,0))))
            tip = output[:,13:17].max()
            depth = output[:,17].max()
            slide = norm(output[begin:,3:5]).max()
            valid = tip<=.12 and depth<=.045 and output[begin:,20].all() and slide<.45
            results.append((int(valid),tip,depth,slide,output[begin:,13:17].max(),output[begin:,17].max(),
                            str(name)+str(round(1000*mass)),output[begin:,20].min()))
    return dict(hypotheses=sum(item[0] for item in results),tip_mm=float(1000*max(item[1] for item in results)),
                depth_mm=float(1000*max(item[2] for item in results)),slide=float(max(item[3] for item in results)),
                moving_tip_mm=float(1000*max(item[4] for item in results)),moving_depth_mm=float(1000*max(item[5] for item in results)),
                predicted_failed='|'.join(item[6] for item in results if not item[0]),
                support_failed='|'.join(item[6] for item in results if not item[7]))


def preview_features(reference,history):
    from research.capture.stage8.response import regressors
    features = regressors(reference)
    if history<=225:
        return features
    acceleration = gaussian_filter1d(reference[:,2,:2],.12/DT,axis=0)
    ticks = np.arange(len(reference))
    delayed = [acceleration[(ticks-delay).clip(min=0)] for delay in range(250,history+1,25)]
    return np.concatenate((features,np.stack(delayed,-1)),axis=-1)


def fit_preview(folder,output,history=225):
    cases = read(folder/'scenes.json')
    if len(cases)!=18 or any(case['index']>=6 or not 10100000<=case['id']<10200000 for case in cases):
        raise ValueError('Only the designated 18 development flights may be fitted')
    inputs,errors = [],[]
    with np.load(folder/'motion.npz') as data:
        for slot,case in enumerate(cases):
            length = data['lengths'][slot]
            reference = data['reference'][:length,slot].astype(float)
            observed = data['net'][:length,slot,:2]-case['start'][:2]
            design = preview_features(reference,history)
            inputs.append(design[625::4].reshape(-1,design.shape[-1]))
            errors.append((observed-reference[:,0])[625::4].ravel())
    matrix,target = np.concatenate(inputs),np.concatenate(errors)
    weights = np.linalg.solve(matrix.T@matrix+25.*np.eye(matrix.shape[1]),matrix.T@target)
    write(output,dict(ids=[case['id'] for case in cases],weights=weights.tolist(),history=history,
                      rms=float(np.mean(target**2)**.5),residual=float(np.mean((target-matrix@weights)**2)**.5)))


def impulse_basis():
    knots = np.linspace(0.,5.,26)
    return CubicSpline(knots,np.eye(len(knots)),bc_type='clamped')(np.arange(626)*DT)[:,1:-1]


def fit_impulse(folder,paired,original,model,output):
    from research.transport.load_response import basis
    cases = read(folder/'scenes.json')
    lookup = {case['id']:slot for slot,case in enumerate(read(paired/'scenes.json'))}
    if len(cases)!=18 or [case['id'] for case in cases]!=original['ids'] or original['ids']!=model['ids']:
        raise ValueError('Mismatched preview calibration scenes')
    kernel = impulse_basis()
    inputs,errors = [],[]
    with np.load(folder/'motion.npz') as before,np.load(paired/'motion.npz') as after:
        for slot,case in enumerate(cases):
            if case['index']>=6 or not 10100000<=case['id']<10200000:
                raise ValueError('Only development responses may be fitted')
            other = lookup[case['id']]
            length = before['lengths'][slot]
            reference = before['reference'][:length,slot].astype(float)
            if length!=after['lengths'][other] or not np.allclose(reference,after['reference'][:length,other]):
                raise ValueError('Paired flight references differ')
            reference = np.concatenate((reference[:1],reference))
            pulse,effect,rate = basis(len(reference)+250)
            drive,expected = preview_response(reference,original,pulse,effect,rate)
            observed = after['net'][:length,other,:2]-before['net'][:length,slot,:2]
            design = fftconvolve(drive[:,:,None],kernel[:,None,:],axes=0)*DT
            inputs.append(design[626:length+1].reshape(-1,kernel.shape[1]))
            errors.append((observed[625:]-expected[626:length+1]).ravel())
    matrix,target = np.concatenate(inputs),np.concatenate(errors)
    weights = np.linalg.solve(matrix.T@matrix+10.*np.eye(matrix.shape[1]),matrix.T@target)
    write(output,dict(model,impulse=weights.tolist(),response_rms=float(target.std()),
                      corrected_rms=float((target-matrix@weights).std())))


def braking_response(path,model,pulse,effect,rate):
    extended = np.pad(path,((0,len(pulse)-len(path)),(0,0),(0,0)),mode='edge')
    error = preview_features(extended,model['history'])@model['weights']
    velocity = np.gradient(error,DT,axis=0)
    hold = slice(len(path)-64,len(path)+125)
    design = np.vstack((effect,.06*pulse,.22*rate,1.5*effect[hold],.75*rate[hold]))
    target = effect.T@error+.22**2*rate.T@velocity
    target += 1.5**2*effect[hold].T@error[hold]+.75**2*rate[hold].T@velocity[hold]
    factor = np.linalg.cholesky(design.T@design+.02*np.eye(design.shape[1]))
    inverse = solve_triangular(factor.T,np.eye(len(factor)))
    initial = -inverse.T@target
    response = pulse@inverse
    def objective(vector):
        delta = vector.reshape(-1,2)-initial
        drive = response@vector.reshape(-1,2)
        excess = np.maximum(norm(drive)-1.48,0.)
        gradient = delta+.5*response.T@(drive*(excess/(1.48+excess))[:,None])
        return .5*np.sum(delta**2)+.25*(excess@excess),gradient.ravel()
    solution = minimize(objective,initial.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':50})
    return inverse@solution.x.reshape(-1,2)


def preview_response(path,model,pulse,effect,rate):
    error = preview_features(path,model.get('history',225))@model['weights']
    terminal = slice(len(path)-64,len(path))
    if 'impulse' in model:
        kernel = impulse_basis()@model['impulse']
        effect = effect+fftconvolve(pulse,kernel[:,None],axes=0)[:len(pulse)]*DT
        rate = np.gradient(effect,DT,axis=0)
        velocity_error = np.gradient(error,DT,axis=0)
        design = np.vstack((effect,.055*pulse,.23*rate,.65*rate[terminal]))
        target = effect[:len(path)].T@error+.23**2*rate[:len(path)].T@velocity_error
        target += .65**2*rate[terminal].T@velocity_error[terminal]
    else:
        design = np.vstack((effect,.08*pulse,.14*rate,rate[terminal]))
        target = effect[:len(path)].T@error
    if model.get('brake_preview'):
        result = braking_response(path,model,pulse,effect,rate)
    else:
        result = np.linalg.solve(design.T@design+.02*np.eye(design.shape[1]),-target)
    correction = pulse[:len(path)]@result
    correction *= (1.5/np.maximum(1.5,norm(correction)))[:,None]
    return correction,effect@result


def compensate(reference,model):
    from research.transport.load_response import basis
    path,command = reference[:2]
    correction,_ = preview_response(path,model,*basis(len(path)+250))
    command[:,2,:,:2] += correction[:,None]


def screened_reference(scene,speed,adaptive,root,cushion,shaping=0.,model=None,rapid=False,sprint=False,formation=None,
                       pace=None):
    attempts = []
    limits = sorted({speed,*[value for value in (3.,2.5,2.,1.5,1.25,1.) if value<speed]},reverse=True)
    for limit,short in ([(speed,True)] if sprint else [])+[(value,False) for value in limits]:
        try:
            reference,stats = make_reference(scene,limit,adaptive,.13 if short else shaping,rapid and limit>=3.,short,
                                             formation,pace)
        except ValueError as error:
            if str(error) not in ('dynamics','no_path','swept_envelope'):
                raise
            attempts.append(f'{limit}:{error}')
            continue
        if model is not None:
            compensate(reference,model)
            if norm(reference[1][:,2]).max()>6.:
                attempts.append(f'{limit}:command')
                continue
        result = forecast(root,scene,reference,cushion)
        if result['hypotheses']==9:
            if len(reference)==4:
                prior = np.repeat(.15*(reference[0][:,2,None]+[0.,0.,9.81]),4,axis=1)
                reference += (prior,)
            return reference,dict(stats,requested=speed,forecast=result,slower_after=attempts,sprint=short)
        attempts.append(f"{limit}:{result['predicted_failed']}")
    raise ValueError('forecast:'+','.join(attempts))


def trial(spec):
    slot,source,speed,adaptive,root,cushion = spec
    scene = read(source) if isinstance(source,Path) else source
    begin = perf_counter()
    row = dict(slot=slot,seed=scene['seed'],level=scene['level'],index=scene['index'],trees=len(scene['columns']),
               baseline=scene['baseline'],adaptive=int(adaptive),feasible=0,reason='',width='',rotation='',configuration_search=False,
               margin='',length='',peak='',acceleration='',duration='',speed=speed,reverse='',span_change='',formation_rate='',
               open_start='',open_stop='',open_length='')
    try:
        reference,stats = make_reference(scene,speed,adaptive)
        row.update(stats,feasible=1)
        if root:
            row.update(forecast(root,scene,reference,cushion),cushion=cushion)
    except ValueError as error:
        if str(error) not in ('no_path','swept_envelope','dynamics'):
            raise
        row.update(reason=str(error))
        if root:
            row.update(hypotheses=0,tip_mm='',depth_mm='',slide='',moving_tip_mm='',moving_depth_mm='',
                       predicted_failed='',support_failed='',cushion=cushion)
    row['seconds'] = perf_counter()-begin
    return row


def gate(folder):
    with (folder/'episodes.csv').open() as stream:
        rows = [row for row in csv.DictReader(stream) if row.get('replay')!='True']
    if (folder/'abort.json').exists() or (folder/'rejected.csv').exists():
        raise ValueError('Incomplete low speed review')
    if len(rows)!=81 or len({row['id'] for row in rows})!=81:
        raise ValueError('Expected 81 distinct review episodes')
    passed = True
    for level,required in enumerate((24,23,21),1):
        group = [row for row in rows if int(row['level'])==level]
        if sorted(int(row['index']) for row in group)!=list(range(27)):
            raise ValueError('Incomplete review group')
        safe = sum(int(row['passed']) for row in group)
        faults = sum('collision' in row['reason'] or float(row['depth_mm'])>45. or float(row['gap'])<=0.
                     or float(row['speed'])!=1. or int(row['ms'])!=2 for row in group)
        print('REVIEW',level,safe,required,'blocking faults',faults)
        passed &= safe>=required and faults==0
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('maps',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--speed',type=float,default=1.)
    parser.add_argument('--fixed',action='store_true')
    parser.add_argument('--blocked',action='store_true')
    parser.add_argument('--forecast',action='store_true')
    parser.add_argument('--cushion',type=float,default=1.4)
    args = parser.parse_args()
    root = args.output.parent if args.forecast else None
    if args.forecast:
        from research.transport.prediction import library
        library(root,True,'smooth')
    specs = [(slot,source,args.speed,not args.fixed,root,args.cushion) for slot,source in enumerate(sorted(args.maps.glob('*.json')))]
    if args.blocked:
        specs = [(slot,blocked_map(10900000+slot),args.speed,not args.fixed,root,args.cushion) for slot in range(18)]
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(trial,specs))
    save_csv(args.output,rows)
    for level in ((0,) if args.blocked else (1,2,3)):
        group = [row for row in rows if row['level']==level]
        print(level,sum(row['feasible'] for row in group),len(group),[(row['index'],row['reason']) for row in group if not row['feasible']])


if __name__=='__main__':
    main()
