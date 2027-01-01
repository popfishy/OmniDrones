"""Budgeted full-order screening using only measured interception requests."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from research.capture.stage7.screen import metrics,prediction
from research.capture.stage8.scenarios import frame
from .planner import plan,impact_motion,ARMS,DT
from .screen import model


EXTREMES = ((.3,.32),(.3,.30),(.1,.30))
REMAINING = tuple((mass,size) for mass in (.1,.2,.3) for size in (.30,.31,.32) if (mass,size) not in EXTREMES)


def stop_margin(plan,columns):
    from omni_drones.planning.net_search import ConfigurationSearch
    from .splice import clearance
    path = plan['reference']
    if (not np.isfinite(path).all() or np.linalg.norm(path[-1,1:])>.001 or
            np.linalg.norm(plan['command'][-1,1:])>.001):
        return -1.
    if columns is None:
        return 1.
    check = ConfigurationSearch(columns,[[1.52,1.52]],.17,(33.,29.))
    return clearance(check,path[:,0,:2],np.full(len(path),plan['angle']),np.full((len(path),2),1.25))


def profiles_for(request,profiles):
    lateral = abs(request['drift']@frame(request['bearing'])[1])
    following = request['drift']@frame(request['bearing'])[0]
    descending = request['drift'][2]<-.3
    order = [(2,.065),(5,.065),(6,.065),(0,.065),(4,.065),(2,.05),(2,.035)]
    sideways = lateral>1. and not descending
    if sideways:
        order = [(2,.065),(5,.045),(2,.045),(0,.05),(6,.045),(4,.045),(2,.035),(5,.065),(6,.065)]
    if lateral>=1.3:
        order = [(2,.05),(2,.065),(5,.065),(6,.065),(2,.035),(4,.065),(0,.065)]
    if following>1. and lateral<.75:
        order = [(2,.075),(2,.085),(2,.055),(5,.065),(6,.065),(2,.065)]
    if request['drift'][2]<-.68:
        order = [(2,.065),(2,.095),(2,.115),(2,.045),(0,.085),(4,.09),(5,.095)]
    elif descending:
        order = [(2,.065),(0,.065),(4,.065),(5,.065),(6,.065),(2,.05),(0,.05)]
    for index,height in order:
        profile = profiles[index].copy()
        profile[6] += height
        if lateral>.75 and index!=4:
            profile[7] += .05 if sideways and height<.065 and lateral<1.3 else .018
        yield profile
        if lateral>=1.3 and not descending:
            profile = profile.copy()
            profile[7] = profiles[index][7]
            yield profile


def solve(root,request,method,control,profiles,budget):
    function,shape = model(root)
    started = perf_counter()
    deadline = started+budget
    options = [request.copy(),*request.pop('alternatives',[])]
    options[0].pop('alternatives',None)
    fallback = None
    count = 0
    with ThreadPoolExecutor(10) as pool:
        speeds = (4.89,4.96,4.83,5.05) if request['drift'][2]<-.68 else (4.83,4.89,4.96,5.05)
        if request['drift'][2]<-.90:
            speeds = (4.96,5.05,4.89)
        if abs(request['drift']@frame(request['bearing'])[1])>=1.3 or (
                abs(request['drift'][2])<.3 and np.linalg.norm(request['drift'][:2])<1. and
                np.linalg.norm(request['goal']-request['target'])<14.):
            speeds = (4.96,4.83,4.89)
        for speed in speeds:
            for option in options:
                if perf_counter()>=deadline-.055:
                    break
                rotation = frame(option['yaw']).T
                start = option['start']@rotation
                meet = option['meet']
                acceleration = option.get('accel',0.)
                velocity = option['drift']@rotation
                target = option['target']@rotation-meet*velocity
                velocity[2] -= acceleration*meet
                target[2] += .5*acceleration*meet*(meet-.002)
                settings = dict(control,intercept_speed=speed)
                try:
                    result = plan(**option,method=method,control=settings)
                except ValueError as error:
                    if str(error)!='Invalid approach or departure':
                        raise
                    continue
                length = result['entry']
                base = result['command'][:length]@rotation
                phase = np.arange(length+3)*DT-meet
                axis = result['frame'][0]@rotation
                forward = np.sign(ARMS@axis)

                def trial(job):
                    drive,mass,size,bias = job
                    if perf_counter()>=deadline-.025:
                        return None
                    output = prediction(function,start,drive,target+bias*cross,shape,(mass,[size]*3,True,[0.]*3),
                                        velocity=velocity,acceleration=acceleration)
                    row = dict(mass=mass,diameter=size,bias=bias,**metrics(output,speed))
                    if output[:,22].any():
                        contact = np.flatnonzero(output[:,22])[0]
                        row['offset'] = float(np.linalg.norm(output[contact,3:5]))
                        row['valid'] = int(row['valid'] and row['offset']<.10)
                    return row

                cross = result['frame'][1]@rotation
                for profile in profiles_for(option,profiles):
                    if perf_counter()>=deadline-.055:
                        break
                    drive = base+impact_motion(phase,profile,forward,axis)[:length]
                    if abs(drive[:,2,:,2]).max()>9. or np.linalg.norm(drive[:,1],axis=2).max()>7.8:
                        continue
                    count += 1
                    if fallback is None:
                        fallback = result
                    trials = []
                    for group in (EXTREMES,REMAINING):
                        rows = list(pool.map(trial,[(drive,mass,size,0.) for mass,size in group]))
                        if any(row is None or not row['valid'] for row in rows):
                            break
                        trials.extend(rows)
                    if len(trials)!=9:
                        continue
                    offsets = list(pool.map(trial,[(drive,.3,.32,bias) for bias in (-.015,.015)]))
                    if any(row is None or row.get('offset',np.inf)>=.15 for row in offsets):
                        continue
                    if (abs(velocity@cross)>1. and max(row['tip'] for row in trials)>.118 and
                            max(row['tip'] for row in offsets)>.120):
                        continue
                    result = plan(**option,method=method,control=dict(settings,yield_profile=profile))
                    if not np.allclose(result['command'][:length]@rotation,drive,atol=1e-8):
                        raise RuntimeError('Impact profile mismatch')
                    if perf_counter()>=deadline:
                        break
                    request.update(option)
                    elapsed = (perf_counter()-started)*1000.
                    result['elapsed_ms'] = elapsed
                    return result,dict(feasible=9,trials=trials,offsets=offsets,profile=profile,attempts=count,intercept_ms=elapsed,
                        maximum_mm=1000*max(row['tip'] for row in trials),depth_mm=1000*max(row['depth'] for row in trials))
    elapsed = (perf_counter()-started)*1000.
    return fallback,dict(feasible=0,attempts=count,intercept_ms=elapsed,ingress_error='deadline' if elapsed>=budget*1000-60 else 'stress')
