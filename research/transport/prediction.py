"""Open-loop prediction on preassigned MSD transport probes, never teacher-forced."""

import ctypes
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.optimize import minimize_scalar
from scipy.signal import detrend

from omni_drones.planning.net_dynamics import CORNERS, MASS, enriched_basis, equilibrium
from omni_drones.planning.net_attachment import profile, payload_mass, TIP_WARNING
from research.common.runtime import read, save_csv, write


def library(root, indi=False, contact_model='legacy'):
    source = Path(__file__).parents[2] / 'omni_drones/planning/cpp/net_rollout.cpp'
    if indi:
        name = 'indi-response-v6.so' if contact_model == 'smooth' else 'indi-response-v4.so'
    else:
        name = 'dynamics-v6.so' if contact_model == 'smooth' else 'dynamics-v3.so'
    binary = root / 'planner' / name
    binary.parent.mkdir(exist_ok=True, parents=True)
    if not binary.exists() or binary.stat().st_mtime < source.stat().st_mtime:
        flags = ['-DINDI_RESPONSE'] if indi else []
        temporary = binary.with_suffix(f'.{os.getpid()}.so')
        subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-I/usr/include/eigen3',*flags,
                        source, '-o', temporary], check=True)
        temporary.replace(binary)
    function = ctypes.CDLL(str(binary)).predict
    function.indi = indi
    function.contact_model = contact_model
    function.restype = None
    function.argtypes = [ctypes.c_int]*5 + [ctypes.c_double]*6 + [np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')]*5
    return function


def rollout_function(root, config, indi=False):
    return library(root, indi, config.get('contact_model', 'legacy'))


def contact_state(folder, config):
    with np.load(folder/'contact.npz') as file:
        state = file['state'].astype(float)
        if config.get('contact_model') != 'smooth':
            return state[..., :7]
        edges = file['edges']
    order = {tuple(sorted(pair)): index for index, pair in enumerate(edges)}
    canonical = [(node, node + 1) for node in range(36) if node % 6 != 5]
    canonical.extend((node, node + 6) for node in range(30))
    if state.shape[-1] != 187 or len(edges) != 60 or set(order) != set(canonical):
        raise ValueError('Smooth replay requires 60 edge normals in a complete 6x6 grid')
    memory = state[..., 7:].reshape(*state.shape[:-1], 60, 3)
    memory[:] = memory[..., [order[pair] for pair in canonical], :]
    return state


def support_minimum(prediction):
    minimum = prediction[:, 19].min()
    if prediction.shape[1] > 20 and not prediction[:, 20].all():
        return min(minimum, 0.)
    return minimum


def load_scene(folder, design='transport'):
    config = read(folder/'config.json')
    if config['net'] != 'msd' or not config['preload'] or config['design'] != design or config['route']!='probe':
        raise ValueError('Require MSD preloaded transport probes')
    file = np.load(folder/'trace.npz')
    data = file['data'].astype(float)
    payload = np.zeros((*data.shape[:2], 7))
    payload[..., 0] = 1.
    if config['mode'] == 'loaded':
        payload = contact_state(folder, config)
    for slot in range(config['count']):
        yield config['base'] + slot, data[:, slot], file['origins'][slot], payload[:, slot], config


def inputs(trace, origin, contact, ms, steps, driven):
    time = np.arange(len(trace)) * .008
    states = trace[:,238:286].reshape(-1,4,12)
    endpoints = states[:, :, :3] - origin
    rates = states[:, :, 6:9]
    drones = trace[:,72:84]
    velocity = np.diff(drones,axis=0,prepend=drones[:1])/.008
    accel = np.diff(velocity,axis=0,prepend=velocity[:1])/.008
    tip = endpoints + rates * (ms/1000)
    lag = np.maximum(np.arange(len(accel))-4,0)
    jerk = (accel-accel[lag])/.032
    initial = np.column_stack((trace[:,96:204], trace[:,286:394], tip.reshape(-1,12), rates.reshape(-1,12),
                               drones, velocity, accel, trace[:,6:12], contact[:, :7], jerk, contact[:, 7:]))
    subtime = np.arange((len(time)-1)*steps) * (.008 / steps)
    if driven:
        curve = CubicHermiteSpline(time - ms/1000, endpoints, rates)
        command = np.column_stack((curve(subtime).reshape(-1,12), curve(subtime,1).reshape(-1,12),
                                   np.zeros((len(subtime),12))))
    else:
        curve = CubicSpline(time, trace[:,84:96])
        command = np.column_stack([curve(subtime, order) for order in range(3)])
    return initial, command.reshape(len(time)-1,steps,36)


def projection(basis):
    weighted = MASS.repeat(3)[:,None] * basis
    project = np.linalg.solve(basis.T @ weighted, basis.T)
    return np.ascontiguousarray(basis.T), np.ascontiguousarray(project.T)


def predict(function, initial, command, config, driven, matrices):
    if getattr(function, 'contact_model', 'legacy') != config.get('contact_model', 'legacy'):
        raise ValueError('C++ rollout library contact_model does not match flight config')
    if initial.shape not in ((289,),(301,),(481,)) or (function.indi and initial.shape==(289,)):
        raise ValueError('Expected a complete rollout state including angular response history for INDI')
    basis, project = matrices
    connector = profile(config)
    mass = payload_mass(config)
    if config.get('contact_model') == 'smooth' and config['mode'] == 'loaded':
        contact = 4
        half = np.asarray(config.get('dimensions', [.4]*3), dtype=float) / 2
        if half.shape != (3,) or not np.all(np.isfinite(half) & (half > 0)):
            raise ValueError('Invalid payload dimensions')
        initial = np.concatenate((initial, np.zeros(481-len(initial)), half, [config.get('shape')=='sphere']))
    else:
        contact = 2 if config.get('shared_nodes') else int(config['mode']=='loaded')
    output = np.empty((len(command), 21 if contact==4 else 20))
    if contact and mass<=0.:
        raise ValueError('Loaded prediction requires positive payload mass')
    function(len(command), command.shape[1], contact, int(driven), len(basis),
             config['stiffness'], config['damping'],connector.stiffness,connector.damping,connector.max_force,mass,
             basis, project, initial, command, output)
    if not np.isfinite(output).all():
        raise ValueError('Non-finite open-loop rollout')
    return output


def attachment_peak(trace):
    return np.maximum(trace[...,26],trace[...,228:232].max(-1))


def evaluate(function, scene, driven, matrices, steps=4, stride=5, warning_margin=0., flight_command=None):
    identifier, trace, origin, contact, config = scene
    initial, command = inputs(trace, origin, contact, config['ms'], steps, driven)
    if not driven and flight_command is not None:
        command = np.repeat(flight_command[1:,None],steps,axis=1)
    failures = np.flatnonzero(trace[:,30:39].any(1))
    end = failures[0] if len(failures) else len(trace)
    starts = np.arange(499, end-125, stride)
    if not len(starts):
        raise ValueError(f'No full windows before failure in scene {identifier}: {end}')
    prediction = np.stack([predict(function, initial[start], command[start:start+125], config, driven, matrices)
                           for start in starts])
    actual = trace[starts[:,None] + np.arange(1,126)]
    forces = np.linalg.norm(actual[...,48:60].reshape(*actual.shape[:2],4,3),axis=-1)
    static = np.linalg.norm(trace[499:550,48:60].reshape(-1,4,3),axis=-1).mean(0)
    relative = actual[...,6:9]-actual[...,:3]
    normal = np.sum(actual[...,12:15]*prediction[...,6:9],axis=-1)
    position = prediction[...,:3]-actual[...,:3]
    error = prediction[...,9:13]-forces
    ratio = np.sqrt(((error/static)**2).mean((0,1)))
    measured = attachment_peak(actual).max(1)>.12
    alarm = prediction[...,13:17].max((1,2))>=TIP_WARNING
    limit = profile(config).max_force
    saturated = actual[...,232:236].max((1,2))>=limit
    warning = prediction[...,18].max(1)>=limit-warning_margin
    lead = None
    if len(failures) and attachment_peak(trace[end])>.12:
        for start in np.arange(499,end,stride):
            if end-start>125:
                continue
            prefix = predict(function,initial[start],command[start:end],config,driven,matrices)
            if prefix[:,13:17].max()>=TIP_WARNING:
                lead = int(end-start)*8
                break
        if lead is None:
            lead = 0
    result = dict(slot=identifier, drive='measured' if driven else 'planned', rank=len(matrices[0]),
                  axis=identifier%100000//2%6, windows=len(starts), first_fail=int(end+1) if len(failures) else 0,
                  net_m=np.sqrt((position[:,-1]**2).sum(-1).mean()),
                  relative_m=np.sqrt(((prediction[:,-1,3:6]-relative[:,-1])**2).sum(-1).mean()),
                  tilt_deg=np.sqrt((np.rad2deg(np.arccos(normal.clip(-1.,1.)))**2).mean()),
                  tension=ratio.max(), tension_each=ratio.tolist(),
                  peak_error=abs(prediction[...,9:13].max((0,1))-forces.max((0,1))).tolist(),
                  overlap=prediction[...,17].max(), tip=prediction[...,13:17].max(),
                  failure_lead_ms=lead,missed=int((measured & ~alarm).sum())+int(lead==0), false_alarm=int((~measured & alarm).sum()),
                  missed_cap=int((saturated & ~warning).sum()), false_cap=int((~saturated & warning).sum()))
    return result


def maneuver_check(root, mode, base):
    candidates = [path for path in (root/'episodes').glob(mode+'-probe-*')
                  if read(path/'config.json')['base']==base]
    folder, = candidates
    config = read(folder/'config.json')
    if (config['count'],config['method'],config['ms'],config['stiffness'],config['damping'])!=(10,'allocated',2,80.,.2):
        raise ValueError('Unexpected maneuver configuration')
    function = rollout_function(root, config)
    summary = {}
    for driven in (True,False):
        rows = [evaluate(function,scene,driven,projection(np.empty((108,0))),steps=8,warning_margin=.15)
                for scene in load_scene(folder,'maneuver')]
        key = rows[0]['drive']
        save_csv(root/'diagnostics'/f'{mode}-{base}-{key}.csv',rows)
        summary[key] = dict(summarize(rows),false_cap=sum(row['false_cap'] for row in rows))
    write(root/'diagnostics'/f'{mode}-{base}.json',summary)
    print(mode,base,summary,flush=True)


def calibration_folders(root, mode):
    folders = {}
    for path in (root/'episodes').glob(mode+'-probe-*'):
        config = read(path/'config.json')
        if config.get('net')!='msd' or config.get('design')!='transport' or config['ms']!=2 or config.get('decay'):
            continue
        base = config['base']
        if base not in range(7100000,7100060,10):
            continue
        if base in folders or config['mode']!=mode or config['count']!=10 or not config['preload']:
            raise ValueError(f'Invalid calibration batch: {path}')
        if (config['stiffness'],config['damping'],config['method'])!=(80.,.2,'allocated'):
            raise ValueError(f'Unexpected calibration setup: {path}')
        with np.load(path/'inputs.npz') as inputs:
            if not np.array_equal(inputs['scene'],np.arange(base,base+10)):
                raise ValueError(f'Incorrect scene IDs: {path}')
        folders[base] = path
    if len(folders)!=6:
        raise ValueError('Require all six calibration batches')
    return [folders[base] for base in sorted(folders)]


def fit_basis(folders, count=36):
    snapshots, anchors = [], []
    for folder in folders:
        for _, trace, origin, _, config in load_scene(folder):
            safe = np.logical_and.accumulate(~trace[:,30:39].any(1))
            nodes = trace[safe,96:204].reshape(-1,36,3)[499::10]
            tips = trace[499:550,238:286].reshape(-1,4,12)[:,:,:3] - origin
            anchors.append(tips - tips.mean(1,keepdims=True))
            snapshots.extend(nodes - nodes.mean(1,keepdims=True))
    tips = np.concatenate(anchors).mean(0)
    shape = equilibrium(tips, config['stiffness'],payload_mass(config),profile(config))
    neutral = shape - shape.mean(0)
    return enriched_basis(neutral, config['stiffness'], np.stack(snapshots), count), shape


def summarize(rows):
    limits = dict(net_m=.10, relative_m=.10, tilt_deg=5., tension=.20, overlap=.045,
                  missed=0, missed_cap=0, first_fail=0)
    worst = {key:float(max(row[key] for row in rows)) for key in limits}
    return dict(**worst, cases=len(rows), windows=sum(row['windows'] for row in rows),
                rejected=[key for key in limits if worst[key]>limits[key]])


def dominant(signal):
    waveform = detrend(signal)*np.hanning(len(signal))
    time = np.arange(len(signal))*.008
    if np.std(waveform)<.0005:
        raise ValueError('Insufficient decay response')
    def power(frequency):
        return -abs(waveform @ np.exp(-2j*np.pi*frequency*time))**2
    grid = np.arange(.15,2.51,.01)
    peak = grid[np.argmin([power(frequency) for frequency in grid])]
    return minimize_scalar(power,bounds=(peak-.01,peak+.01),method='bounded').x


def check_decay(root, mode):
    candidates = {}
    for path in (root/'episodes').glob(mode+'-probe-*'):
        config = read(path/'config.json')
        if config.get('net')=='msd' and config.get('design')=='transport' and config['ms']==2:
            if config['base'] in candidates:
                raise ValueError('Duplicate probe assignment')
            candidates[config['base']] = path
    folder, = [path for path in candidates.values() if read(path/'config.json').get('decay')]
    function = rollout_function(root, read(folder/'config.json'))
    basis,shape = fit_basis([candidates[7100000+offset] for offset in range(0,60,10)])
    results = []
    for identifier,trace,origin,contact,config in load_scene(folder):
        if identifier%100000//2%6 not in (0,1):
            continue
        axis = identifier%100000//2%6
        actual = dominant(trace[924:,axis])
        for count in (0,4,8,12,24,36):
            matrices = projection(basis[:,:12+count if count else 0])
            for driven in (True,False):
                initial,command = inputs(trace,origin,contact,config['ms'],4,driven)
                output = predict(function,initial[549],command[549:],config,driven,matrices)
                estimated = dominant(output[374:,axis])
                results.append(dict(slot=len(results),scene=identifier,driven=driven,modes=count,actual=actual,
                                    estimate=estimated,error=abs(estimated/actual-1),
                                    rmse=np.sqrt(np.mean((output[374:,axis]-trace[924:,axis])**2))))
    save_csv(root/'diagnostics'/('decay-'+mode+'.csv'),results)
    static = []
    for offset in range(0,60,10):
        folder = candidates[7200000+offset]
        for identifier,trace,origin,contact,config in load_scene(folder):
            measured = trace[499:550,48:60].reshape(-1,4,3).sum(1).mean(0)
            weight = (.4+payload_mass(config))*9.81
            static.append(dict(slot=identifier,force=np.linalg.norm(measured-[0.,0.,weight])/weight,
                               sag=abs(shape[CORNERS,2].mean()-shape[:,2].mean()-trace[499:550,18:22].mean())))
    save_csv(root/'diagnostics'/('static-'+mode+'.csv'),static)
    print(mode, max(row['force'] for row in static), max(row['sag'] for row in static))


def validate(root, mode, fit_base, validation_base):
    if fit_base+60 > validation_base:
        raise ValueError('Calibration and validation must not overlap')
    folders = {}
    keys = set()
    for folder in sorted((root/'episodes').glob(f'{mode}-probe-*')):
        config = read(folder/'config.json')
        if config.get('net')!='msd' or config.get('design')!='transport' or config['ms']!=2 or config.get('decay'):
            continue
        if config['base'] in folders or config['count']!=10:
            raise ValueError(f'Ambiguous batch at {folder}')
        folders[config['base']] = folder
        keys.add((config.get('shared_nodes',False),config['preload'],config['method'],config['stiffness'],config['damping'],profile(config),payload_mass(config),config.get('contact_model','legacy')))
    if len(keys)!=1:
        raise ValueError('Use a single matched configuration')
    calibration = [folders[fit_base+offset] for offset in range(0,60,10)]
    validation = [folders[validation_base+offset] for offset in range(0,60,10)]
    basis, shape = fit_basis(calibration)
    function = rollout_function(root,config)
    output = root/'model'/'msd'/mode
    output.mkdir(parents=True,exist_ok=True)
    np.savez(output/'basis.npz',basis=basis,shape=shape)
    summary = {}
    for count in (0, 4, 8, 12, 24, 36):
        matrices = projection(basis[:, :12+count if count else 0])
        for driven in (True,False):
            rows = [evaluate(function,scene,driven,matrices) for folder in validation for scene in load_scene(folder)]
            key = rows[0]['drive'] + '-' + str(count)
            save_csv(output/(key+'.csv'),rows)
            summary[key] = summarize(rows)
            print(key, summary[key], flush=True)
    write(output/'windows.json',dict(net='msd',mode=mode,shared_nodes=next(iter(keys))[0],fit=fit_base,validation=validation_base,
                                    contact_model=config.get('contact_model','legacy'),
                                    attachment_profile=config.get('attachment_profile','A'),payload_mass=payload_mass(config),
                                    scope='low-amplitude windows only',metrics=summary))
