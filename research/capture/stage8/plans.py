from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks

from research.capture.stage7.reference import ARMS, DT, SOURCE, tables, smooth, derivatives
from research.transport.dynamic import balanced_reference, bend_windows, solve_knots
from research.transport.flight import tracking
from research.transport.load_response import basis
from research.transport.mission import corridor, norm
from .response import regressors
from .scenarios import frame, target_stream


BINARY = SOURCE/'planner/minco'
ORIGIN = np.array([10.8,0.,3.65])


@lru_cache(None)
def route_data(route):
    variant = {'paper-circle':'marginarc','spatial':'hspatial','figure-eight':'height2','s-curve':'hspatial'}[route]
    path, = (SOURCE/'planner'/variant).glob('*/plan.npz')
    with np.load(path) as contents:
        plan = dict(contents)
    if route=='s-curve':
        knots = plan['knots'].copy()
        knots[:,0,1] = [0.,.05,2.98,-3.,3.05,-1.9,0.]
        knots[:,0,2] = [3.2,3.4,4.4,4.7,4.1,3.3,3.2]
        knots[:,1:] /= .96**np.arange(1,3)[None,:,None]
        plan = solve_knots(BINARY,plan,plan['durations']*.96,knots)
    duration = plan['durations'].sum()
    dense = np.linspace(0.,duration,int(np.ceil(duration*2000))+1)
    fields = balanced_reference(plan,dense)
    clock = np.minimum(np.arange(int(np.ceil(duration/DT))+1)*DT,duration)
    values = {key:CubicSpline(dense,fields[key])(clock) for key in ('commands','corners','reference','force','normal')}
    ref = values['reference']
    ref[:,0] -= ref[0,0].copy()
    commands = tracking(values,.18,3)
    commands[[0,-1],1:] = 0.
    if route=='s-curve':
        arc = np.r_[0.,norm(np.diff(ref[:,0],axis=0)).cumsum()]
        points = ref[np.searchsorted(arc,np.r_[np.arange(.2,arc[-1],.2),arc[-1]]),0]
    else:
        points = corridor(BINARY,route,2)
    return commands,ref,values['force'],values['normal'],points,plan['durations']


def transport(route, seed=None):
    command,ref,forces,normals,points,durations = route_data(route)
    rng = np.random.default_rng(seed)
    for trial in range(13):
        augment = seed is not None and trial<12
        scale = rng.uniform(.90,1.10) if augment else 1.
        vertical = rng.uniform(.90,1.10) if augment else 1.
        mirror = rng.choice([1,-1]) if augment else 1
        turn = route in ('spatial','s-curve')
        rotation = np.diag([1.,mirror,1.]) @ frame(np.pi/2 if turn else 0.)
        transform = np.diag([scale,scale,vertical]) @ rotation
        arms = np.array([[-1,1,0],[1,1,0],[-1,-1,0],[1,-1,0]])
        order = norm(arms[None]@rotation-arms[:,None]).argmin(1)
        pace = np.sqrt(scale)*rng.uniform(.965,1.) if augment else 1.
        indices = np.minimum(np.arange(int(np.ceil((len(ref)-1)*pace))+1)/pace,len(ref)-1)
        def sample(values):
            return CubicSpline(np.arange(len(values)),values)(indices)
        path = sample(ref)@transform / pace**np.arange(3)[None,:,None]
        windows = bend_windows('spatial' if turn else route,durations*pace,path)
        inside = norm(path[:,0,:2]+ORIGIN[:2]).max()<28.
        if not augment or (inside and (windows[:,1:] >= [3.15,4.41]).all() and norm(path[:,2]).max()<10.5):
            break
    drive = sample(command)[:,:,order]@transform / pace**np.arange(3)[None,:,None,None]
    force = sample(forces)[:,order]@rotation
    force += .15*(path[:,2]-sample(ref)[:,2]@rotation)[:,None]
    axis = sample(normals)@rotation
    return drive,path,force,axis,points@transform,windows


def intercept(case, start, target):
    speed = case['speed']
    approach = 21.6/speed if case['legacy'] else 2*(target[0]-start[0])/speed
    delta = speed-4.97
    lift = .1635 + .025*delta - .015*(target[2]-start[2]-.64)
    args = SimpleNamespace(speed=speed,approach=approach,height=-.425,pitch=.16,rise=.35,
                           spread=-.038,cushion=0.,variant=4,sweep=None,
                           intercept=[.0003,lift,-.1713-.02*delta,-.4342*4.97/speed,.51,.0061])
    if speed<4.5:
        args.height,args.pitch,args.rise,args.intercept = -.52,.10,.25,None
    return args


def braking_phase(reference):
    speed = norm(reference[:,1])
    slowing = -(reference[:,1]*reference[:,2]).sum(-1)/np.maximum(.1,speed)
    active = smooth((slowing-.15)/1.35)*smooth((speed-2.)/.8)
    return gaussian_filter1d(active,.16/DT)


@lru_cache(8)
def response_basis(length):
    pulse,effect,rate = basis(length+250)
    design = np.vstack((effect,.08*pulse,.14*rate,1.6*rate[-160:]))
    gram = design.T@design+.02*np.eye(design.shape[1])
    return pulse,effect,rate,gram


def bend_feedforward(reference,windows,inward=0.,model=None):
    pulse,effect,rate,gram = response_basis(len(reference))
    constraints = []
    for start,_,_ in windows:
        window = slice(int(start),int(start)+51)
        tangent = reference[window,1,:2]/norm(reference[window,1]).clip(.1)[:,None]
        constraints.append(rate[window].T@tangent/51.)
    matrix = np.array(constraints)
    inverse = np.linalg.solve(gram,matrix.transpose(1,0,2).reshape(len(gram),-1)).reshape(len(gram),-1,2)
    response = np.einsum('ind,njd->ij',matrix,inverse)
    def project(offset):
        correction = np.linalg.solve(gram,effect[:len(reference)].T@offset)
        change = np.einsum('ind,nd->i',matrix,correction)
        return correction-np.einsum('nkd,k->nd',inverse,np.linalg.solve(response,change))
    if model is not None:
        features = regressors(reference)
        return np.stack([pulse@project(-features@component) for component in model],axis=1)
    deficit = (3.36-windows[:,1]).clip(0.,.22)
    weights = np.einsum('nkd,k->nd',inverse,np.linalg.solve(response,deficit))
    if inward:
        tangent = reference[:,1,:2]/norm(reference[:,1,:2]).clip(.4)[:,None]
        acceleration = reference[:,2,:2]
        lateral = acceleration-(tangent*acceleration).sum(1,keepdims=True)*tangent
        offset = gaussian_filter1d(lateral,.12/DT,axis=0)*inward/7.
        offset *= .16/norm(offset).clip(.16)[:,None]
        weights += project(offset)
    acceleration = pulse@weights
    return acceleration*min(1.,1.2/max(.01,norm(acceleration).max()))


def heave_preview(drive,gain):
    clock = np.arange(len(drive))*DT
    vertical = drive[:,2,:,2].mean(1)
    height = np.zeros_like(clock)
    for sign,threshold,lead,spread,amplitude in ((-1,3.,.26,.20,.064),(1,2.8,.18,.14,.034)):
        peaks = find_peaks(sign*vertical,distance=round(.8/DT),height=threshold)[0]
        for peak in peaks:
            strength = smooth((sign*vertical[peak]-threshold)/.8)
            height += sign*amplitude*strength*np.exp(-.5*((clock-clock[peak]+lead)/spread)**2)
    return derivatives(gain*height*smooth(clock/.6)*smooth((clock[-1]-clock)/.6))


def plan_case(case,route,training=False,clearance=0.,bend_gain=0.,yield_distance=0.,pitch_delta=0.,
              fast_pitch=0.,release_lead=0.,heave_gain=0.,lift_lead=0.,inward=0.,model=None,bow=0.):
    axes = frame(case['yaw'])
    start = np.asarray(case['start'])@axes.T
    measurements,age = target_stream(case,6000)
    target = measurements[375]@axes.T
    args = intercept(case,start,target)
    if args.intercept:
        args.intercept[-1] -= clearance
        args.pitch += pitch_delta
        args.intercept[3] -= lift_lead*smooth((4.12-args.approach)/.52)
    crossing = 3.+args.approach
    end = crossing + 21.6/args.speed
    entry = round((end-2.3)/DT)
    turns = None
    horizon = int(np.ceil((end+2.)/DT))
    if route!='line':
        drive,ref,load,axis,points,windows = transport(route,case['id'] if training and not case['legacy'] else None)
        horizon = entry+len(ref)-1+250
        turns = dict(join=entry+199,windows=windows[:,0].astype(int)+entry-1,corridor=(points+ORIGIN)@axes)
    clock = np.arange(horizon+1)*DT
    packet,mid = tables(args,[start],[target],clock-3.)
    command,path,force,normal = [value[:,0] for value in packet]
    heave = np.zeros((len(clock),3))
    feed = None
    if fast_pitch and args.speed>4.97:
        phase = clock-crossing
        amplitude = fast_pitch*smooth((args.speed-4.97)/.27)
        tilt = smooth((phase+.85)/.7)*smooth((.80-release_lead-phase)/.65)
        command[:,:,:,2] -= derivatives(amplitude*tilt)[:,:,None]*ARMS[:,0]
    if yield_distance and args.speed>=4.5:
        phase = clock-crossing
        pulse = smooth((phase+.40)/.64)*smooth((1.40-phase)/.95)
        command[:,:,:,0] -= derivatives(yield_distance*pulse)[:,:,None]
    if bow and args.speed>=4.5:
        phase = clock-crossing
        pulse = smooth(phase/.46)*smooth((1.20-phase)/.74)
        command[:,:,:,2] += derivatives(bow*pulse)[:,:,None]*(ARMS[:,0]>0.)
    if route!='line':
        indices = np.clip(np.arange(len(clock))-entry,0,len(ref)-1)
        path += ref[indices]
        command += drive[indices]
        if heave_gain:
            heave[entry:entry+len(drive)] = heave_preview(drive,heave_gain)
        if bend_gain:
            correction = bend_feedforward(ref,windows,inward)*bend_gain
            command[entry:,2,:,:2] += correction[:,None]
        if model is not None:
            feed = np.zeros((len(clock),2,2))
            feed[entry:] = bend_feedforward(ref,windows,model=model)@axes[:2,:2]
        blend = smooth((clock-entry*DT)/1.6)
        command[:,:,:,2] += derivatives(.046*smooth((clock-entry*DT)/1.8))[:,:,None]
        force += blend[:,None,None]*(load[indices]-force)
        normal += blend[:,None]*(axis[indices]-normal)
        normal /= norm(normal)[:,None]
    if not np.isfinite(command).all() or (np.abs((path[:,0]@axes)[:,:2])>[33.,28.]).any():
        raise ValueError('Invalid or out-of-field reference')
    return dict(command=command@axes,reference=path@axes,force=force@axes,normal=normal@axes,braking=braking_phase(path),
                target=measurements[:horizon+1],age=age[:horizon+1],frame=axes,turns=turns,
                mid=mid,entry=entry,horizon=horizon,heave=heave,feed=feed)
