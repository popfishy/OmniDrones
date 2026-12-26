"""Identify and check a local closed-loop sampled model from paired probe batches."""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import periodogram

from research.common.runtime import read, write


def features(trace):
    reference = trace[...,39:42]
    velocity = trace[...,42:45]
    forces = trace[...,48:60].reshape(*trace.shape[:2],4,3)
    state = np.concatenate((trace[...,:3]-reference, trace[...,3:6]-velocity,
                            trace[...,6:9]-trace[...,:3],trace[...,12:15],trace[...,18:22],
                            np.linalg.norm(forces,axis=-1), trace[...,72:84].reshape(*trace.shape[:2],4,3).mean(2)-reference),-1)
    differential = trace[...,86]-trace[...,95]
    inputs = np.concatenate((velocity,trace[...,45:48],differential[...,None]),-1)
    return state,inputs


def forecast_errors(state,inputs,model):
    previous,current = state[:-26],state[1:-25]
    count = len(current)
    if not count:
        raise ValueError('Need two initial samples and a full second of prediction')
    for step in range(1,26):
        history = np.concatenate((current,previous,inputs[step:step+count],inputs[step+1:step+1+count]),axis=-1)
        current,previous = history@model,current
    return current-state[26:]


def forecast_stats(errors,center):
    def rms(values):
        return float(np.sqrt(np.mean(np.sum(values**2,axis=-1))))
    return dict(tension=float(np.sqrt(np.mean((errors[...,16:20]/center[16:20])**2))),
                tilt_deg=float(np.rad2deg(rms(errors[...,9:12]))),
                net_m=rms(errors[...,:3]),relative_m=rms(errors[...,6:9]))


def check_flights(folders,mode,model_dir):
    with np.load(model_dir/f'{mode}.npz') as fitted:
        center,model = fitted['center'],fitted['model']
    errors = []
    for folder in folders:
        config = read(folder/'config.json')
        if config.get('net','hybrid')!='hybrid' or config['mode']!=mode or config['route'] in ('hover','probe'):
            raise ValueError(f'Expected hybrid {mode} transport traces: {folder}')
        with np.load(folder/'plan.npz') as plan, np.load(folder/'trace.npz') as trace:
            end = 625+int(np.ceil(plan['durations'].sum()/.008))
            motion = trace['data'][624:end]
        if len(motion)!=end-624 or motion[:,:,30:39].any():
            raise ValueError(f'Full safe motion required: {folder}')
        state,inputs = features(motion[::5].astype(float))
        errors.append(forecast_errors(state-center,inputs,model).reshape(-1,len(center)))
    combined = np.concatenate(errors)
    return dict(windows=len(combined),**forecast_stats(combined,center))


def identify(folder, mode, output):
    config = read(folder/'config.json')
    if config.get('net','hybrid')!='hybrid' or config['mode']!=mode or config['route']!='probe':
        raise ValueError(f'Expected hybrid {mode} probes: {folder}')
    data = np.load(folder/'trace.npz')['data'].astype(float)
    if data.shape[1]!=20 or data[:,:,30:39].any():
        raise ValueError('Need two complete safe groups of ten probes')
    steady = data[500:550]
    force = steady[:,:10,48:60].reshape(-1,4,3).mean(0)
    arms = steady[:,:10,60:72].reshape(-1,4,3).mean(0)
    mass = .6 if mode=='loaded' else .4
    state,inputs = features(data[499::5])
    center = state[:10,:10].mean((0,1))
    state -= center
    history = np.concatenate((state[1:-1],state[:-2],inputs[1:-1],inputs[2:]),-1)
    fit = history[:,:10].reshape(-1,history.shape[-1])
    target = state[2:,:10].reshape(-1,len(center))
    model = np.linalg.solve(fit.T@fit+1e-5*np.eye(fit.shape[-1]), fit.T@target)
    errors = forecast_errors(state[:,10:],inputs[:,10:],model)
    def frequency(group):
        freq,power = periodogram(group,fs=25.,axis=0,nfft=2048,window='hann')
        return float(freq[1+power[1:].sum((1,2)).argmax()])
    prediction = state[-46:,10:].copy()
    excitation = inputs[-46:,10:]
    for index in range(2,len(prediction)):
        prediction[index] = np.concatenate((prediction[index-1],prediction[index-2],
                                            excitation[index-1],excitation[index]),1)@model
    train_freq = frequency(state[-44:,:10,:3])
    predicted_freq = frequency(prediction[2:,:,:3])
    test_freq = frequency(state[-44:,10:,:3])
    test_force = steady[:,10:,48:60].reshape(-1,4,3).mean(0)
    stats = dict(static_force=float(np.linalg.norm(test_force.sum(0)-[0.,0.,mass*9.81])/(mass*9.81)),
                 sag_m=float(abs(steady[:,10:,18:22].mean()-arms[:,2].mean())),
                 **forecast_stats(errors,center),
                 train_hz=train_freq, test_hz=test_freq, predicted_hz=predicted_freq, frequency_error=abs(predicted_freq/test_freq-1),
                 max_probe_acc=float(np.linalg.norm(data[:,:,45:48],axis=-1).max()))
    stats['passed'] = all(stats[key]<=limit for key,limit in dict(static_force=.05,sag_m=.02,tension=.2,
                         tilt_deg=5.,net_m=.1,relative_m=.1,frequency_error=.2).items())
    output.mkdir(parents=True,exist_ok=True)
    np.savez(output/f'{mode}.npz',model=model,center=center,force=force,arms=arms,mass=mass)
    write(output/f'{mode}.json',dict(stats,source=str(folder),fit_slots=list(range(10)),test_slots=list(range(10,20))))
    print(mode,stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs='*')
    parser.add_argument('--batch',type=Path)
    parser.add_argument('--net',choices=['msd','hybrid'])
    parser.add_argument('--fit-base',type=int,default=7100000)
    parser.add_argument('--validation-base',type=int,default=7200000)
    parser.add_argument('--mode',choices=['empty','loaded'],required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--physics-model',action='store_true')
    action.add_argument('--output',type=Path)
    action.add_argument('--check-model',type=Path,help='Evaluate a saved model on complete flights without fitting')
    args = parser.parse_args()
    if args.physics_model:
        if args.net != 'msd' or not args.batch or args.folders:
            parser.error('Independent roller requires --net msd --batch PATH, never a hybrid model')
        from research.transport.prediction import validate
        validate(args.batch,args.mode,args.fit_base,args.validation_base)
    elif args.net=='msd' or args.batch:
        parser.error('Use --physics-model for an MSD batch')
    elif args.check_model and args.folders:
        print(args.mode,check_flights(args.folders,args.mode,args.check_model))
    elif len(args.folders)==1:
        identify(args.folders[0],args.mode,args.output)
    else:
        parser.error('Fit on a single probe batch')
