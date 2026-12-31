"""Run the same open-loop full-net stress cases for every candidate."""

from functools import lru_cache
from time import perf_counter

import numpy as np

from omni_drones.planning.net_attachment import PROFILES
from omni_drones.planning.net_dynamics import REST,CORNERS,equilibrium
from research.capture.stage7.screen import metrics,prediction
from research.capture.stage8.scenarios import frame
from research.transport.prediction import library
from .planner import plan


@lru_cache(1)
def model(root):
    return library(root,True,'smooth'),equilibrium(REST[CORNERS],80.,connector=PROFILES['D'])


def screen(root,request,result,hypotheses=None):
    function,shape = model(root)
    begin = perf_counter()
    local = frame(request['yaw']).T
    start = request['start']@local
    target = request['target']@local
    velocity = None
    if 'meet' in request:
        velocity = request['drift']@local
        target -= request['meet']*velocity
    drive = result['command'][:result['entry']]@local
    trials = []
    for name,dimensions,rotation in (hypotheses or [('cube',[.4]*3,[0.,0.,0.]),('box',[.35,.4,.45],[-15.,12.,55.]),
                                     ('sphere',[.45]*3,[0.,0.,0.])]):
        for mass in (.1,.2,.3):
            output = prediction(function,start,drive,target,shape,(mass,dimensions,name=='sphere',rotation),velocity=velocity)
            trial = dict(shape=name,mass=mass,**metrics(output,result['speed']))
            if velocity is not None and trial['valid']:
                contact = np.flatnonzero(output[:,22])[0]
                trial['offset'] = float(np.linalg.norm(output[contact,3:5]))
                trial['valid'] = int(trial['offset']<.19)
            trials.append(trial)
    return dict(trials=trials,elapsed_ms=(perf_counter()-begin)*1000.,
                maximum_mm=float(max(row['tip'] for row in trials)*1000.),
                depth_mm=float(max(row['depth'] for row in trials)*1000.),
                feasible=sum(row['valid'] for row in trials))


def select(root,request,method,control,candidates):
    started = perf_counter()
    choices = []
    for index,profile in enumerate([None,*candidates]):
        settings = {} if profile is None else dict(yield_profile=profile)
        reference = plan(**request,method=method,control=settings)
        forecast = screen(root,request,reference)
        cost = (9-forecast['feasible'])*20.+max(0.,forecast['maximum_mm']-110.)
        cost += sum(max(0.,row['slide']-.32)*25.+max(0.,4.58-row['speed'])*80. for row in forecast['trials'])
        if forecast['depth_mm']>45.:
            cost += 10000.
        choices.append((cost,index,settings,forecast))
    _,index,settings,forecast = min(choices,key=lambda item:item[0])
    selected = plan(**request,method=method,control=dict(control,**settings))
    forecast.update(selected=index,profile=settings,alternatives=[item[0] for item in choices])
    selected['elapsed_ms'] = (perf_counter()-started)*1000.
    return selected,forecast
