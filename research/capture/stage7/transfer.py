"""Blend a moving pickup into the released Stage 6 circle, without reseating."""

import numpy as np
from scipy.interpolate import CubicSpline
import torch

from research.transport.dynamic import balanced_reference
from research.transport.flight import tracking
from research.transport.mission import corridor,norm
from .reference import SOURCE,DT,derivatives,smooth


JOIN = 200
ORIGIN = np.array([10.8,0.,3.65])


def circle():
    folder = SOURCE/'planner/marginarc'/('loaded-'+'paper-circle-2')
    plan = dict(np.load(folder/'plan.npz'))
    duration = plan['durations'].sum()
    dense = np.linspace(0.,duration,int(np.ceil(duration*2000))+1)
    fields = balanced_reference(plan,dense)
    clock = np.minimum(np.arange(int(np.ceil(duration/DT))+1)*DT,duration)
    samples = {key:CubicSpline(dense,fields[key])(clock) for key in ('commands','corners','reference','force','normal')}
    reference = samples['reference']
    reference[:,0] += ORIGIN-reference[0,0]
    commands = tracking(samples,.18,3)
    commands[[0,-1],1:] = 0.
    boundaries = np.r_[0.,plan['durations'].cumsum()]
    curve = reference[:,1]
    bend = norm(np.cross(curve,reference[:,2]))/np.maximum(norm(curve),.05)
    windows = []
    for left,right in ((2,4),(5,9),(10,12)):
        begin,end = np.round(boundaries[[left,right]]/DT).astype(int)
        windows.append(begin+int(np.convolve(bend[begin:end],np.ones(51),'valid').argmax()))
    with np.load(SOURCE/'planner/load-response/paper-circle-marginarc-sharing.npz') as learned:
        for key in ('coeff','durations'):
            np.testing.assert_array_equal(learned[key],plan[key])
        drive = learned['drive']
    return dict(reference=reference,command=commands,force=samples['force'],normal=samples['normal'],
                windows=np.array(windows),corridor=corridor(SOURCE/'planner/minco','paper-circle',2)+ORIGIN,drive=drive)


def schedule(speed,overlap=2.3):
    entry = round((3.+43.2/speed-overlap)/DT)
    return entry,entry+JOIN


def connect(packet,speed,route,overlap=2.3):
    command,path,forces,normals = packet
    origin,join = schedule(speed,overlap)
    horizon = len(path)
    indices = np.clip(np.arange(horizon)-origin,0,len(route['command'])-1)
    command += route['command'][indices,None]
    path += route['reference'][indices,None]-route['reference'][0]
    elapsed = (np.arange(horizon)-origin)*DT
    lift = .046*smooth(elapsed/1.8)
    command[:,:,:,:,2] += derivatives(lift)[:,None,:,None]
    phase = elapsed-(route['windows'][0]+25)*DT
    tangent = -.155*(phase+.22)*np.exp(-.5*((phase+.22)/.36)**2)
    approach = np.exp(-.5*((elapsed-6.36)/.65)**2)
    exit_turn = np.exp(-.5*((elapsed-11.66)/.65)**2)
    command[:,:,:,:,0] += derivatives(tangent-.075*approach+.085*exit_turn)[:,None,:,None]
    command[:,:,:,:,1] += derivatives(.076*approach-.080*exit_turn)[:,None,:,None]
    for values,key in ((forces,'force'),(normals,'normal')):
        weight = smooth((np.arange(horizon)-origin)/JOIN).reshape((-1,)+(1,)*(values.ndim-1))
        values += weight*(route[key][indices,None]-values)
    normals /= norm(normals)[...,None]
    return dict(join=join-1,windows=route['windows']+origin-1,corridor=route['corridor'])


def adapt(packet,observer,route,speed,overlap=2.3):
    command,_,forces,normals = packet
    origin,join = schedule(speed,overlap)
    begin = origin
    steps = torch.arange(begin,len(command),device=command.device)
    blend = ((steps-begin)/min(100,join-begin)).clamp(0.,1.)
    blend = blend.square()*(3.-2.*blend)
    preview = ((.043+.18*(observer.estimate-.2))/DT).round().long().clamp(3,8)
    ahead = (steps[:,None]+preview).clamp_max(len(command)-1)
    slots = torch.arange(command.shape[1],device=command.device)
    for values in (command,forces,normals):
        values[begin:].lerp_(values[ahead,slots],blend.view((-1,)+(1,)*(values.ndim-1)))
    features = torch.stack((torch.ones_like(observer.mass),(observer.estimate-.2)/.1,(observer.sag-.915)/.06),1).clamp(-1.,1.)
    drive = command.new_tensor(route['drive'])
    correction = .60*torch.einsum('sk,ktd->tsd',features,drive[:,(steps-origin).clamp(0,drive.shape[1]-1)])
    correction *= 1.5/correction.norm(dim=-1,keepdim=True).clamp_min(1.5)
    command[begin:,:,2,:,:2] += correction[:,:,None]*blend[:,None,None,None]
