"""Fit a common carrier feedforward table on S4 development flights."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.signal import fftconvolve, impulse
from scipy.ndimage import gaussian_filter1d

from research.common.runtime import read
from research.transport.dynamic import bend_windows
from research.transport.mission import rotation


def features(mass, sag):
    if not np.isfinite([mass,sag]).all():
        raise ValueError('Non-finite payload observations')
    return np.stack((np.ones_like(mass), (mass-.2)/.1, (sag-.915)/.06),-1).clip(-1.,1.)


def basis(length):
    clock = np.arange(length)*.008
    pulse = np.exp(-.5*((clock[:,None]-clock[::32])/.22)**2)
    phase = np.clip(np.minimum(clock,clock[-251]-clock)/.55,0.,1.)
    pulse *= (phase**2*(3.-2.*phase))[:,None]
    suspension = [1.056,12.93]
    denominator = np.polyadd(np.polymul([.4,1.,4.7,5.1],[1.,*suspension]),[5.,6.,0.,0.])
    kernel = impulse((suspension,denominator),T=clock)[1]
    displacement = fftconvolve(pulse,kernel[:,None],axes=0)[:length]*.008
    return pulse,displacement,np.gradient(displacement,.008,axis=0)


def identify(root, route, variant, method, output):
    signals, conditions = [], []
    for folder in sorted((root/'pilots').glob('loaded-'+route+'-*')):
        config = read(folder/'config.json')
        if (config['variant'],config['method'],config.get('load_trim'))!=(variant,method,'preview'):
            continue
        if (config['payload_split']!='develop' or config['observer']!='S4' or config['ms']!=2
                or not config['review'] or config['sensor_stress']!='none' or config['base']!=7710000
                or config['count']!=9 or (folder/'abort.json').exists()):
            raise ValueError('Expected a completed 2 ms S4 development preview')
        trace = np.load(folder/'trace.npz')['data'][624:].astype(float)
        plan = dict(np.load(folder/'plan.npz'))
        mass = np.load(folder/'observer.npz')['data'][624,:,0]
        sag = np.array(read(folder/'adaptation.json')['sag_m'])
        conditions.extend(features(mass,sag))
        for slot,scene in enumerate(read(folder/'scenes.json')):
            transform = np.array(scene['rotation']).T
            if scene['mirror']:
                transform[:,1] *= -1
            state = trace[:,slot]
            reference = state[:,39:48].reshape(-1,3,3)@transform
            error = (state[:,6:9]-state[:,39:42])@transform
            signals.append((error[:,:2],(state[:,3:6]@transform)[:,:2]))
    if len(signals)!=9:
        raise ValueError('Need one balanced development preview batch')
    inputs = np.array(conditions)
    samples = np.stack(signals)
    regression = np.linalg.solve(inputs.T@inputs+.25*np.eye(3),inputs.T)
    error,velocity = np.einsum('ij,jktd->kitd',regression,samples)
    pulse,effect,rate = basis(len(reference))
    windows = bend_windows(route,plan['durations'],reference)
    design = np.vstack((effect,.08*pulse,.14*rate,1.6*rate[-160:]))
    objective = np.zeros((3,len(design),2))
    objective[:,:len(effect)] = -error
    objective[:,-160:] = -1.6*velocity[:,-160:]
    gram = np.kron(design.T@design+.02*np.eye(design.shape[1]),np.eye(2))
    force = np.einsum('tn,ktd->knd',design,objective).reshape(3,-1)
    constraints,targets = [], []
    for start,_,_ in windows:
        window = slice(int(start),int(start)+51)
        speed = samples[:,1,window]
        direction = speed.mean(0)
        direction /= np.linalg.norm(direction,axis=1,keepdims=True)
        constraints.append((rate[window].T@direction/51.).ravel())
        targets.append(regression@(3.235-(speed*direction).sum(2).mean(1)))
    constraints = np.array(constraints)
    inverse = np.linalg.solve(gram,constraints.T)
    weights = np.linalg.solve(gram,force.T)
    weights += inverse@np.linalg.solve(constraints@inverse,np.array(targets)-constraints@weights)
    weights = weights.T.reshape(3,-1,2)
    drive = np.einsum('tn,knd->ktd',pulse,weights)
    for index,(condition,sample) in enumerate(zip(inputs,samples)):
        command = np.einsum('k,ktd->td',condition,drive)
        offset = np.einsum('k,knd->nd',condition,weights)
        predicted = sample[1]+rate@offset
        speeds = [np.linalg.norm(predicted[int(start):int(start)+51],axis=1).mean() for start,_,_ in windows]
        print(index, np.round([np.linalg.norm(command,axis=1).max(),np.sqrt(((sample[0]+effect@offset)**2).sum(1).mean()),
                               np.linalg.norm(predicted[-64:],axis=1).max(),*speeds],3))
    with output.open('xb') as stream:
        np.savez(stream,route=route,variant=variant,method=method,drive=drive,coeff=plan['coeff'],durations=plan['durations'])


def response_drive(folder, args, plan, mass, sag):
    with np.load(folder/f'{args.route}-{args.variant}-{args.method}.npz') as model:
        for key in ('route','method','variant'):
            if str(model[key])!=getattr(args,key):
                raise ValueError('Different response model')
        for key in ('coeff','durations'):
            np.testing.assert_array_equal(model[key],plan[key])
        drive = np.einsum('sk,ktd->tsd',features(mass,sag),model['drive'])
    for slot in range(args.count):
        if (args.base+slot)%2:
            drive[:,slot,1] *= -1
        drive[:,slot] = drive[:,slot]@rotation(args,slot)[:2,:2]
    return drive


def adapt_carriers(folder,args,plan,observer,commands,forces,normals,path):
    preview = observer.motion_preview()
    if observer.sag_samples < 80 or not torch.isfinite(observer.sag).all():
        raise ValueError('Insufficient marker samples for adaptation')
    adaptation = dict(preview_ticks=preview.tolist(),sag_m=observer.sag.tolist())
    steps = torch.arange(len(commands), device=commands.device)
    slots = torch.arange(args.count, device=commands.device)
    blend = ((steps-625)/100.).clamp(0.,1.)
    blend = (blend.square()*(3.-2.*blend))[:,None]
    ahead = (steps[:,None]+preview).clamp_max(len(commands)-1)
    for values in (commands,forces,normals):
        values.lerp_(values[ahead,slots],blend.view(*blend.shape,*([1]*(values.ndim-2))))
    if args.load_trim in ('response','blend','relief','dual','span','bank','lift','liftblend','tangent','gentle'):
        drive = response_drive(folder,args,plan,
                               observer.mass.cpu().numpy(),observer.sag.cpu().numpy())
        correction = commands.new_tensor(drive)*(1. if args.load_trim in ('response','lift') else .60)
        correction *= 1.5/correction.norm(dim=-1,keepdim=True).clamp_min(1.5)
        commands[625:625+len(drive),:,2,:,:2] += correction[:,:,None]
        adaptation['peak_correction'] = correction.norm(dim=-1).amax(0).tolist()
        if args.load_trim in ('lift','liftblend','tangent','gentle') and args.route=='figure-eight':
            gain = ((observer.mass-.21)/.08).clamp(0.,1.)
            centers = commands.new_tensor(plan['durations'].cumsum()[[8,20]])-.36
            phase = (steps[:,None]*.008 - 5. - centers)/.12
            amplitude = [.03456,.02592] if args.load_trim=='lift' else [.03456,.03456]
            height = (torch.exp(-.5*phase.square())@commands.new_tensor(amplitude))[:,None]*gain
            rate = torch.gradient(height,spacing=.008,dim=0)[0]
            commands[...,2] += torch.stack((height,rate,torch.gradient(rate,spacing=.008,dim=0)[0]),2)[...,None]
            adaptation['lift_gain'] = gain.tolist()
            if args.load_trim in ('tangent','gentle'):
                deep = ((observer.sag-.94)/.035).clamp(0.,1.)*gain
                centers = commands.new_tensor(plan['durations'].cumsum()[[2,14]])-.28
                phase = (steps[:,None]*.008 - 5. - centers)/.26
                gains = [.28,-.42] if args.load_trim=='tangent' else [.13,-.24]
                position = (phase*torch.exp(-.5*phase.square()))@commands.new_tensor(gains)*.26
                rate = torch.gradient(position,spacing=.008)[0]
                pulse = torch.stack((position,rate,torch.gradient(rate,spacing=.008)[0]),1)
                axes = commands.new_tensor(np.stack([rotation(args,slot)[0,:2] for slot in range(args.count)]))
                commands[...,:2] += pulse[:,None,:,None,None]*(deep[:,None]*axes)[:,None,None]
                adaptation['tangent_gain'] = deep.tolist()
        if args.load_trim in ('relief','dual','span','bank') and args.route=='spatial':
            phase = (steps.float()*.008 - 5. - 8.42)/.20
            gain = ((observer.mass-.21)/.08).clamp(0.,1.)
            height = -.064*torch.exp(-.5*phase.square())[:,None]*gain
            if args.load_trim=='dual':
                light = ((.18-observer.mass)/.065).clamp(0.,1.)
                for center in (8.17,10.18):
                    phase = (steps.float()*.008 - 5. - center)/.20
                    height -= .104*torch.exp(-.5*phase.square())[:,None]*light
                adaptation['light_gain'] = light.tolist()
            rate = torch.gradient(height,spacing=.008,dim=0)[0]
            vertical = torch.stack((height,rate,torch.gradient(rate,spacing=.008,dim=0)[0]),2)
            commands[:,:,:,:,2] += vertical[:,:,:,None]
            adaptation['relief_gain'] = gain.tolist()
            if args.load_trim=='bank':
                corners = observer.corners[...,:2]
                arms = corners-corners.mean(1,keepdim=True)
                light = ((.18-observer.mass)/.065).clamp(0.,1.)
                clock = steps.float()*.008-5.
                phase = torch.minimum(clock-5.3,13.6-clock).clamp(0.,1.)
                phase = phase**3*(10.-15.*phase+6.*phase**2)
                filtered = gaussian_filter1d(path[:,:,2,:2].cpu().numpy(),.14/.008,axis=0)
                lateral = commands.new_tensor(filtered)[(steps+36).clamp_max(len(steps)-1)]
                bank = (.38/9.81)*(lateral[:,:,None]*arms).sum(-1)*(phase[:,None]*light)[:,:,None]
                rate = torch.gradient(bank,spacing=.008,dim=0)[0]
                commands[...,2] += torch.stack((bank,rate,torch.gradient(rate,spacing=.008,dim=0)[0]),2)
                adaptation['bank_m'] = bank.abs().amax((0,2)).tolist()
            if args.load_trim=='span':
                corners = observer.corners[...,:2]
                axis = torch.nn.functional.normalize(corners-corners.mean(1,keepdim=True),dim=-1)
                light = ((.18-observer.mass)/.065).clamp(0.,1.)
                clock = steps.float()*.008-5.
                phase = torch.minimum((clock-5.7)/1.1,(13.6-clock)/1.9).clamp(0.,1.)
                extension = .18*phase**3*(10.-15.*phase+6.*phase**2)
                rate = torch.gradient(extension,spacing=.008)[0]
                spread = torch.stack((extension,rate,torch.gradient(rate,spacing=.008)[0]),1)
                commands[...,:2] += spread[:,None,:,None,None]*(light[:,None,None]*axis)[:,None]
                adaptation['span_m'] = (.18*light).tolist()
    if args.load_trim=='curvature':
        from research.transport.flight import curvature_drive
        gain = observer.curvature_gain()
        drive = commands.new_tensor(curvature_drive(path.cpu().numpy()))
        correction = drive[:,slots]*gain[None,:,None]
        correction *= (1.5/correction.norm(dim=-1,keepdim=True).clamp_min(1.5))
        commands[:,:,2,:,:2] += correction[:,:,None]
        adaptation['curvature_s2'] = gain.tolist()
        adaptation['peak_correction'] = correction.norm(dim=-1).amax(0).tolist()
    return adaptation


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('route')
    parser.add_argument('variant')
    parser.add_argument('method')
    args = parser.parse_args()
    folder = args.root/'planner'/'load-response'
    folder.mkdir(exist_ok=True)
    identify(**vars(args),output=folder/f'{args.route}-{args.variant}-{args.method}.npz')
