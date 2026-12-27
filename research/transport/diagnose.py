"""Matched, frozen-state allocator comparison. This is not a closed-loop flight."""

import argparse
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import normalize

from omni_drones.controllers.net_indi import CornerAllocator, PredictiveAllocator
from research.common.runtime import read, save_csv, write
from research.transport.mission import tables


def prelimit(root, output):
    from research.transport.flight import tracking_inputs
    from research.transport.prediction import attachment_peak, inputs, library, predict, projection
    functions = {}
    matrices = projection(np.empty((108,0)))
    records = []
    for folder in sorted((root/'episodes').glob('loaded-*')):
        config = read(folder/'config.json')
        if (not 7300000<=config['base']<7400000 or config['planner']!='dynamic-minco'
                or config['review'] or not (folder/'trace.npz').exists()):
            continue
        if not np.load(folder/'trace.npz')['data'][:,:,30].any():
            continue
        config,data,origins,payload,commands = tracking_inputs(folder)
        for slot in range(config['count']):
            trace = data[:,slot].astype(float)
            failures = np.flatnonzero(trace[:,30:39].any(1))
            if not len(failures) or attachment_peak(trace[failures[0]])<=.12:
                continue
            end = failures[0]
            for driven in (True,False):
                initial,command = inputs(trace,origins[slot],payload[:,slot],config['ms'],8,driven)
                if not driven:
                    command = np.repeat(commands[1:,slot].reshape(-1,1,36),8,axis=1)
                for horizon in (125,50,25,10,5):
                    start = end-horizon
                    if start<499:
                        continue
                    cm = config.get('contact_model','legacy')
                    functions.setdefault(cm, library(root, contact_model=cm))
                    result = predict(functions[cm],initial[start],command[start:end],config,driven,matrices)
                    actual = trace[start+1:end+1,228:232].max(0)
                    peak = result[:,13:17].max(0)
                    records.append(dict(slot=slot,folder=folder.name,variant=config['variant'],method=config['method'],
                        scene=config['base']+slot,ms=config['ms'],failure_s=(end+1)*.008,lead_ms=horizon*8,
                        drive='measured' if driven else 'planned',peak_mm=1000*attachment_peak(trace[end]),
                        forecast_mm=1000*peak.max(),net_cm=100*np.linalg.norm(result[-1,:3]-trace[end,:3]),
                        substep_mm=(1000*actual).tolist(),predicted_mm=(1000*peak).tolist()))
    if not records:
        raise ValueError('No development windows ending at first attachment failure')
    save_csv(output,records)


def symmetry(folder, output):
    from omni_drones.planning.net_dynamics import CORNERS, REST
    config = read(folder/'config.json')
    if config['design']!='symmetry' or config['mode']!='loaded' or config['count']!=10:
        raise ValueError('Require ten loaded symmetry probes')
    with np.load(folder/'inputs.npz') as inputs:
        offsets = inputs['offset'][:,0]
        scenes = inputs['scene']
        motion = inputs['motion']
    data = np.load(folder/'trace.npz')['data']
    force = np.linalg.norm(data[:,:,48:60].reshape(len(data),10,4,3),axis=-1)
    bias = data[:,:,6:8]-data[:,:,:2]
    start = 562
    corners = REST[CORNERS,:2]
    records = []
    for slot, turns in enumerate((0,2,1,3,0,0,2,2,0,0)):
        rotation = np.linalg.matrix_power(np.array([[0,-1],[1,0]]),turns)
        mapping = np.linalg.norm((corners@rotation.T)[:,None]-corners,axis=2).argmin(1)
        np.testing.assert_allclose(motion[:,slot,:,:2]@rotation,motion[:,0,:,:2],atol=1e-8)
        response = force[start:,slot][:,mapping]
        raw = data[start:,slot,232:236]
        saturated = raw>=2.
        event = np.flatnonzero(saturated.any(1))
        failures = np.flatnonzero(data[:,slot,30:39].any(1))
        records.append(dict(slot=slot,scene=int(scenes[slot]),net=config['net'],degrees=turns*90,
            offset_mm=1000*offsets[slot],initial_bias_mm=(1000*bias[500:start,slot].mean(0)).tolist(),
            peak_bias_mm=1000*np.linalg.norm(bias[start:,slot],axis=1).max(),
            force_rmse_N=np.sqrt(np.mean((response-force[start:,0])**2)),
            force_spread_N=np.ptp(response.mean(0)),peak_demand_N=raw.max(),
            peak_tip_mm=1000*data[start:,slot,228:232].max(),
            first_saturated=int(saturated[event[0]].argmax()) if event.size else None,
            saturated_ticks=saturated.sum(0).tolist(),first_failure=int(failures[0]+1) if failures.size else 0))
    save_csv(output,records)


def compare(folder, output):
    trace = torch.from_numpy(np.load(folder/'trace.npz')['data'])
    args = SimpleNamespace(**read(folder/'config.json'))
    plan = np.load(folder/'plan.npz')
    commands, _, forces = tables(plan,args,np.arange(len(trace)+3)*.008)
    reference = torch.tensor(forces[1:len(trace)+1],dtype=trace.dtype)
    shape = (len(trace),args.count,4,3)
    arms = trace[:,:,60:72].reshape(shape)
    relative = trace[:,:,204:216].reshape(shape)
    relative_rate = torch.diff(relative,dim=0,prepend=relative[:1])/.008
    carriers = trace[:,:,72:84].reshape(shape)
    chord = carriers - trace[:,:,:3,None].transpose(2,3) - arms + relative - torch.tensor([0.,0.,.06])
    directions = normalize(chord,dim=-1)
    demand = reference.sum(2)
    torque = torch.linalg.cross(arms,reference).sum(2)
    baseline = CornerAllocator(arms[0],.008,1.8)
    enhanced = PredictiveAllocator(arms[0],.008,1.8)
    targets, latencies = [], []
    for tick in range(624,len(trace)):
        prior = reference[tick].norm(dim=-1)
        if tick==624:
            for solver in (baseline,enhanced):
                solver.previous.copy_(trace[tick-1,:,216:220])
        values = (arms[tick],directions[tick],demand[tick],torque[tick],torch.full_like(prior,1.8),
                  chord[tick].norm(dim=-1)>.84,prior)
        old,residual,failed = baseline.solve(*values)
        start = time.perf_counter()
        new,error,degraded,moment,predicted = enhanced.forecast(*values,relative[tick],relative_rate[tick])
        latencies.append((time.perf_counter()-start)*1000)
        targets.append(torch.cat((old,new,predicted,residual[:,None],error[:,None],failed[:,None],
                                  degraded[:,None],moment.norm(dim=-1,keepdim=True)),1))
    targets = torch.stack(targets).numpy()
    rows = []
    for slot in range(args.count):
        data = trace[:,slot].numpy()
        failure = np.flatnonzero(data[:,30:39].any(1))
        stop = failure[0]+1 if len(failure) else len(data)
        valid = data[624:stop]
        load = np.linalg.norm(valid[:,48:60].reshape(-1,4,3),axis=-1)
        saturation = load>=1.9999
        hits = np.flatnonzero(saturation.any(1))
        tip = np.linalg.norm(valid[:,204:216].reshape(-1,4,3),axis=-1)
        metrics = targets[:len(valid),slot]
        alerts = np.flatnonzero((metrics[:,8:12]>=.12).any(1))
        earliest = alerts[0] if len(alerts) else None
        rows.append(dict(slot=slot,first_fail=stop if len(failure) else 0,first_saturated=int(saturation[hits[0]].argmax()) if len(hits) else None,
                         saturation_ms=(saturation.sum(0)*8).tolist(),peak_N=load.max(0).tolist(),peak_tip=tip.max(0).tolist(),
                         rotor_saturation=int(valid[:,224:228].any(1).sum()),initial_bias=(data[499:624,6:8]-data[499:624,:2]).mean(0).tolist(),
                         first_alert=int(earliest+625) if earliest is not None else None,
                         lead_ms=int((len(valid)-1-earliest)*8) if earliest is not None and len(failure) else None,
                         prior_max=metrics[:,:4].max(),predictive_max=metrics[:,4:8].max(),
                         residual=metrics[:,12].mean(),predicted_residual=metrics[:,13].mean(),fallback=int(metrics[:,14].sum()),
                         degraded=int(metrics[:,15].sum()),moment_error=metrics[:,16].mean(),
                         peak_unload=(metrics[:,:4]-metrics[:,4:8]).max()))
    save_csv(output.with_suffix('.csv'),rows)
    write(output.with_suffix('.json'),dict(scope='Frozen observations; approximate anchors and backward differences',
          reference_switch=float(abs(commands[625]-commands[624]).max()),
          target_switch=float(abs(trace[624,:,216:220]-trace[623,:,216:220]).max()),
          median_p99_ms=np.percentile(latencies,[50,99]).tolist(),count=args.count))
    print(rows[0])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--symmetry',action='store_true')
    mode.add_argument('--prelimit',action='store_true')
    args = parser.parse_args()
    if args.prelimit:
        prelimit(args.folder,args.output)
    elif args.symmetry:
        symmetry(args.folder,args.output)
    else:
        compare(args.folder,args.output)
