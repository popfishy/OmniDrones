"""Measurement-only interception and continuous minimum-snap departure."""

from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d

from omni_drones.planning.net_minco import Solver, ARMS
from research.capture.stage7.reference import DT, curve, derivatives, smooth, tables
from research.capture.stage8.plans import BINARY, ORIGIN, intercept, response_basis, regressors
from research.capture.stage8.scenarios import frame


def choose(start,target,goal,method):
    incoming = (target-start)[:2]
    direct = np.arctan2(incoming[1],incoming[0])
    if method=='P0':
        return direct,4.97
    def cost(pair):
        angle,speed = pair
        axis = frame(angle)[0,:2]
        length = incoming@axis
        cross = incoming-length*axis
        exit_leg = (goal-target)[:2]-10.8*axis
        turn = 1.-exit_leg@axis/max(.01,np.linalg.norm(exit_leg))
        return (np.linalg.norm(exit_leg)/2.2+.18*cross@cross+2.*turn+
                30.*(speed-4.98)**2+.2*length/speed+20.*max(0.,8.5-length)**2)
    candidates = [(angle,speed) for angle in np.arange(-6,6)*np.pi/6 for speed in (4.9,5.1,5.3)]
    best = sorted(candidates,key=cost)[:3]
    trials = [minimize(cost,seed,method='L-BFGS-B',bounds=[(None,None),(4.9,5.3)]) for seed in best]
    return min(trials,key=lambda result:result.fun).x


def departure(goal,dynamic=False):
    delta = goal-ORIGIN
    length = np.linalg.norm(delta)
    direction = delta/max(length,1.e-9)
    turn = max(0.,-direction[0])
    speed = min(2.2,np.sqrt(length*.8))
    ramp = min(2.45,length/max(speed,1.e-9))
    if dynamic and ramp<1.2:
        ramp = 1.2
        speed = length/ramp
    coast = length/max(speed,1.e-9)
    times = np.array([0.,ramp,coast,coast+ramp])
    if times[2]-times[1]<.4:
        times = np.array([0.,ramp,2.*ramp])
    knots = np.zeros((len(times),3,15))
    knots[-1,0,:3] = delta
    knots[1,0,:3] = direction*ramp*speed/2
    knots[-2,0,:3] = delta-knots[1,0,:3]
    knots[1:-1,1,:3] = speed*direction
    bend = turn*(min(1.65,.5*length) if dynamic else 1.65)*(1. if delta[1]>=0 else -1.)
    knots[1,0,1] += bend
    if bend:
        knots[1,1,1] += bend*.26
    solver = Solver(BINARY)
    try:
        clock = np.arange(int(np.ceil(times[-1]/DT))+1)*DT
        return curve(solver,times,knots,clock)[:,:,:3]
    finally:
        solver.close()


def rotation(yaw,heading,clock,mid):
    change = (heading-yaw+np.pi/4)%(np.pi/2)-np.pi/4
    angle = yaw+change*smooth(clock/(mid-.95))
    poses = np.stack((np.cos(angle),np.sin(angle),-np.sin(angle),np.cos(angle)),1).reshape(-1,2,2)
    initial = .625*ARMS[:,:2]
    rotated = initial@poses
    order = np.linalg.norm(rotated[-1,:,None]-(initial@frame(heading)[:2,:2])[None],axis=2).argmin(1)
    return derivatives(rotated-rotated[0]),order


def feedforward(ref,weights):
    pulse,effect,_,gram = response_basis(len(ref))
    features = regressors(ref)
    return np.stack([pulse@np.linalg.solve(gram,effect[:len(ref)].T@(-features@component)) for component in weights],1)


def forest_leg(columns,adaptive,origin,axes,goal):
    from .forest import solve
    from .crossing import crossing
    route = solve(columns,adaptive)
    if not route:
        raise ValueError('Infeasible forest exit')
    packet,margin = crossing(columns,route,flying=True)
    section = packet[0][packet[2]].copy()
    section[:,0] += goal-[20.,0.,0.]
    section[:,0] -= origin
    section = section@axes.T
    section[:,0] -= ORIGIN
    delta = section[0,0]
    duration = max(5.,float(np.linalg.norm(delta))/1.2)
    duration = np.ceil(duration/DT)*DT
    times = np.array([0.,duration*.5,duration])
    knots = np.zeros((3,3,15))
    knots[-1,:,:3] = section[0]
    knots[1,0,:3] = .44*delta
    knots[1,1,:3] = 1.36*delta/duration
    solver = Solver(BINARY)
    try:
        approach = curve(solver,times,knots,np.arange(round(duration/DT))*DT)[:,:,:3]
    finally:
        solver.close()
    if ((approach[:,0]+ORIGIN)@axes+origin)[:,0].max()>6.01:
        raise ValueError('Premature forest entry')
    return np.concatenate((approach,section)),len(approach),any(state[3] for state in route),margin


def impact_motion(phase,profile,forward,axis):
    lower,shift,advance,width,bank,release = profile[:6]
    pulse = smooth((phase+advance)/width)*smooth((release-phase)/.85)
    pulse = derivatives(pulse)[:,:,None]
    motion = pulse[:,:,:,None]*(shift*axis)
    vertical = pulse*(lower+bank*forward)
    if len(profile)>=8:
        height,pitch = profile[6:8]
        lift = smooth((phase+1.6)/.9)*smooth((2.2-phase)/1.2)
        tilt = smooth((phase+.85)/.7)*smooth((.8-phase)/.65)
        vertical += derivatives(height*lift)[:,:,None]-derivatives(pitch*tilt)[:,:,None]*forward
    if len(profile)==12:
        drop,lean,begin,duration = profile[8:]
        recovery = smooth((phase-begin)/duration)*smooth((1.5-phase)/.75)
        vertical += derivatives(recovery)[:,:,None]*(drop+lean*forward)
    motion = np.repeat(motion,4,axis=2)
    motion[:,:,:,2] += vertical
    return motion


def plan(start,target,yaw,goal,method,control,columns=None,adaptive=False,meet=None,bearing=None,drift=None,accel=0.):
    begin = perf_counter()
    angle,speed = choose(start,target,goal,method) if meet is None else (bearing,21.6/(544*DT))
    angle += control.get('heading_shift',0.)
    speed = control.get('intercept_speed',speed)
    axes = frame(angle)
    origin = target*[1.,1.,0.]
    local,center,destination = [(value-origin)@axes.T for value in (start,target,goal)]
    align = control.get('align',False)
    approach = control.get('approach_mode','standard')
    lead = 0.
    transfer_start = 3.
    if align:
        staging = center-[10.8,0.,.64]
        delta = staging-local
        transfer_time = max(2.8,1.45*np.sqrt(np.linalg.norm(delta)))
        half_period = 1.57
        if approach!='standard':
            transfer_start = .48
        overlap = 2.15 if approach=='direct' else 0.
        if approach=='balanced':
            overlap = np.clip(1.67-.24*np.linalg.norm(delta),.55,1.6)
        lead = np.ceil((transfer_time+2.*half_period+transfer_start-3.-overlap)/DT)*DT
        local = staging
    args = intercept(dict(speed=speed,legacy=False),local,center)
    args.approach *= control.get('approach_ratio',1.)
    args.intercept[3] -= .05*smooth((4.12-args.approach)/.52)
    if 'impact' in control:
        shift,lift,tilt,timing,duration,height,pitch = control['impact']
        args.intercept[:5] = np.asarray(args.intercept[:5])+[shift,lift,tilt,timing,duration]
        args.height += height
        args.pitch += pitch
    if meet is not None:
        transfer_start += meet-3.-args.approach-lead
        lead = meet-3.-args.approach
    crossing = 3.+lead+args.approach
    advance = control.get('phase_gain',0.)*smooth((args.approach-4.1)/2.25)
    if advance:
        args.intercept[3] += advance
    entry = round((crossing+21.6/speed-2.3)/DT)
    if columns is not None:
        ref,arrival,contract,margin = forest_leg(columns,adaptive,origin,axes,goal)
    else:
        ref = departure(destination,meet is not None)
    horizon = entry+len(ref)-1+375
    if meet is not None:
        horizon += 625
    clock = np.arange(horizon+1)*DT
    packet,mid = tables(args,[local],[center],clock-3.-lead)
    command,path,_,normal = [value[:,0] for value in packet]
    if align:
        mid += lead
        weights = np.convolve([.60,.40],[.60,.40])
        fraction = sum(weight*smooth((clock-transfer_start-half_period*index)/transfer_time) for index,weight in enumerate(weights))
        transfer = derivatives(fraction[:,None]*delta)
        path += transfer
        path[:,0] -= delta
        command += transfer[:,:,None]
        rise = .46*(smooth(clock/3.)-smooth((clock-lead)/3.))
        command[:,:,:,2] += derivatives(rise)[:,:,None]
        path[:,:,2] += derivatives(rise*.25/.46)
    phase = clock-crossing
    if meet is not None:
        moving = drift@axes.T
        carry = moving*np.array([.5,.65,.75])
        carry[0] = min(carry[0],.27)
        envelope = smooth((phase+5.8)/5.)*smooth((7.6-phase)/7.)
        displacement = (phase*envelope)[:,None]*carry
        if abs(moving[1])>1.05 and abs(moving[2])<.3 and np.linalg.norm(destination-ORIGIN)<3.:
            displacement[:,:2] *= smooth((6.8-phase)/6.2)[:,None]
        lateral = np.clip((abs(moving[1])-.95)/.35,0.,1.)
        displacement[:,1] -= .045*lateral*moving[1]*smooth((phase+2.2)/1.5)*smooth((2.6-phase)/1.8)
        if moving[2]<-.68:
            descent = smooth((phase+4.6)/3.4)*smooth((5.-phase)/3.4)
            displacement[:,2] = descent*carry[2]*1.45*(np.tanh((phase-.24)/1.45)+np.tanh(.24/1.45))
        else:
            displacement[:,2] *= smooth((3.6-phase)/3.)
        translation = derivatives(displacement)
        path += translation
        translation[:,0,:2] += .12*translation[:,2,:2]
        translation[:,2,:2] += .18*gaussian_filter1d(np.gradient(translation[:,2,:2],DT,axis=0),6,axis=0)-.2*translation[:,1,:2]+.8*translation[:,2,:2]
        command += translation[:,:,None]
        relative = np.array([speed,0.,args.rise])+carry-moving
        roll = args.pitch*relative[1]/relative[0]
        pulse = smooth((phase+.85)/.7)*smooth((.8-phase)/.65)
        command[:,:,:,2] -= derivatives(pulse)[:,:,None]*roll*ARMS[:,1]
    if advance:
        def pitch_pulse(time):
            return smooth((time+.85)/.7)*smooth((.80-time)/.65)
        correction = pitch_pulse(phase-advance)-pitch_pulse(phase)
        command[:,:,:,2] -= derivatives(args.pitch*correction)[:,:,None]*ARMS[:,0]
    tilt = .065*smooth((speed-4.97)/.27)*smooth((phase+.85)/.7)*smooth((.6-phase)/.65)
    command[:,:,:,2] -= derivatives(tilt)[:,:,None]*ARMS[:,0]
    if 'yield_profile' in control:
        command += impact_motion(phase,control['yield_profile'],ARMS[:,0],np.array([1.,0.,0.]))
    base = command.copy()
    indices = np.clip(np.arange(len(clock))-entry,0,len(ref)-1)
    path += ref[indices]
    translation = ref[indices,0].copy()
    translation[:,:2] += .12*ref[indices,2,:2]
    translation[:,2] += .046*smooth((clock-entry*DT)/1.8)
    drive = derivatives(translation)
    drive[:,2,:2] += (.8*ref[indices,2,:2]-.2*drive[:,1,:2]+
                      .18*gaussian_filter1d(np.gradient(drive[:,2,:2],DT,axis=0),6,axis=0))
    command += drive[:,:,None]
    path = path@axes
    path[:,0] += origin
    force = np.repeat((path[:,2]+[0.,0.,9.81])[:,None,:],4,axis=1)*.15
    spin,order = rotation(yaw,angle,clock-transfer_start,lead+3.-transfer_start if align else mid)
    command = command[:,:,order]@axes
    command[...,:2] += spin
    if columns is not None:
        align = smooth((clock-entry*DT)/(arrival*DT-.5))
        turn = angle*(1.-align)
        matrices = np.stack([np.cos(turn),np.sin(turn),-np.sin(turn),np.cos(turn)],1).reshape(-1,2,2)
        relative = .625*ARMS[order,:2]@matrices
        progress = path[:,0,0]-6.
        pulse = smooth((progress-2.)/4.)*smooth((18.-progress)/4.)*contract
        relative[:,:,1] -= .15*pulse[:,None]*ARMS[order,1]
        command[...,:2] += derivatives(relative-relative[0])
    base = base[:,:,order]@axes
    base[...,:2] += spin
    feed = np.zeros((len(clock),2,2))
    if control.get('response_gain'):
        filtered = feedforward(ref,control['response_weights'])@axes[:2,:2]
        feed[entry:entry+len(filtered)] = filtered
    speed_peak = np.linalg.norm(command[:,1],axis=-1).max()
    if not np.isfinite(command).all() or speed_peak>=8 or (abs(path[:,0,:2])>[33.,28.]).any():
        raise ValueError('Invalid approach or departure')
    corridor = goal[None]
    if columns is not None:
        corridor = path[entry+arrival:horizon-375:25,0]
    turns = dict(join=entry+199,windows=np.array([],int),corridor=corridor,autonomous=True)
    return dict(command=command,reference=path,force=force,normal=normal,frame=axes,turns=turns,
                mid=mid,entry=entry,horizon=horizon,feed=feed,preview_hold=0.,response_gain=control.get('response_gain',0.),
                speed=float(speed),angle=float(angle),braking=np.zeros(len(clock)),empty=base,
                elapsed_ms=(perf_counter()-begin)*1000.)
