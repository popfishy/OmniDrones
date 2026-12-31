"""Find measurement-conditioned candidates, without reading the scenario payload."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
from time import perf_counter

import numpy as np
from scipy.stats import qmc

from research.capture.stage7.reference import DT,ARMS
from research.capture.stage7.screen import metrics,prediction
from research.capture.stage8.scenarios import frame
from research.common.runtime import read,write
from .planner import plan,impact_motion
from .screen import model,screen
from .morph import DIAMETERS


def choices(count):
    samples = qmc.Sobol(6,seed=6620).random_base2(count)
    profiles = np.array([-.14,-.19,.04,.45,-.105,1.15])+samples*[.25,.30,.39,.44,.18,.93]
    return [[0.,0.,.25,.6,0.,1.5],*profiles.tolist()]


def aligned_profiles(rebound=False):
    proposals = [
        [.04454,-.10492,.42359,.63290,-.05568,2.13612,-.00334,.01856],
        [.04236,-.11609,.42039,.62471,-.04827,1.98138,-.01328,.03245],
        [.04942,-.07652,.38945,.60394,-.01090,2.06878,-.01146,.09000],
        [-.00017,-.07238,.28999,.61154,-.00225,1.87494,.00391,.05908],
    ]
    if rebound:
        proposals += [
            [.03478,-.10313,.34929,.55027,-.05308,2.14916,-.00507,.01630,-.00690,-.02647,.18494,.47074],
            [.04703,-.10117,.35936,.55813,-.05528,2.12433,-.01489,.01743,-.00498,-.02441,.14428,.47344],
            [.03838,-.09204,.32216,.49662,-.03622,2.15000,-.01467,.03381,-.00256,-.02500,.15303,.46150],
        ]
    return [[*profile[:6],profile[6]+dz,*profile[7:]] for dz in (0.,-.012,.012,-.024,.024,-.036,.036,-.006,.006)
            for profile in proposals]


def search(root,request,method,control,profiles):
    function,shape = model(root)
    begin = perf_counter()
    rotation = frame(request['yaw']).T
    start,target = request['start']@rotation,request['target']@rotation
    velocity = None
    if 'meet' in request:
        velocity = request['drift']@rotation
        target -= request['meet']*velocity
    reference = plan(**request,method=method,control=control)
    length = reference['entry']
    base = reference['command'][:length]@rotation
    phase = np.arange(length)*DT-reference['mid']-3.
    axes = reference['frame']@rotation
    forward = np.sign(ARMS@axes[0])
    diameters = control.get('sphere_diameters')
    hypotheses = [('sphere',[size]*3,[0.,0.,0.]) for size in diameters] if diameters else None
    best = None
    for index,profile in enumerate(profiles):
        drive = base+impact_motion(phase,profile,forward,axes[0])
        if abs(drive[:,2,:,2]).max()>9. or np.linalg.norm(drive[:,1],axis=2).max()>7.8:
            continue
        if best is not None:
            heavy = ([(.3,[size]*3,True,[0.,0.,0.]) for size in diameters] if diameters else
                     [(.3,[.45]*3,True,[0.,0.,0.]),(.3,[.35,.4,.45],False,[-15.,12.,55.]),(.3,[.4]*3,False,[0.,0.,0.])])
            if not all(metrics(prediction(function,start,drive,target,shape,trial,velocity=velocity),reference['speed'])['valid'] for trial in heavy):
                continue
        result = dict(reference,command=drive@rotation.T)
        forecast = screen(root,request,result,hypotheses) if hypotheses else screen(root,request,result)
        cost = (9-forecast['feasible'])*1000.+forecast['maximum_mm']+forecast['depth_mm']*.35
        if control.get('rebound') and not diameters and forecast['feasible']==9:
            compact = []
            for mass,size in ((.3,.35),(.3,.385),(.1,.35)):
                trial = mass,[size]*3,True,[0.,0.,0.]
                compact.append(metrics(prediction(function,start,drive,target,shape,trial),reference['speed']))
            forecast['compact'] = compact
            cost += max(item['tip'] for item in compact)*1800.+sum(20.*(1-item['valid']) for item in compact)
        if best is None or cost<best[0]:
            best = cost,profile,forecast
        if velocity is not None and forecast['feasible']==9 and forecast['maximum_mm']<118.:
            break
        if control.get('rebound'):
            if 'compact' in forecast and all(row['valid'] for row in compact) and cost<342.:
                break
        elif forecast['feasible']==9 and (not control.get('align') or forecast['maximum_mm']<114.):
            break
    if best is None:
        return None,None
    _,profile,forecast = best
    selected = plan(**request,method=method,control=dict(control,yield_profile=profile))
    final = screen(root,request,selected,hypotheses) if hypotheses else screen(root,request,selected)
    if 'compact' in forecast:
        final['compact'] = forecast['compact']
    final.update(profile=profile,attempts=index+1)
    selected['elapsed_ms'] = (perf_counter()-begin)*1000.
    return selected,final


def portfolio(root,request,method,control,profiles):
    begin = perf_counter()
    if control.get('align'):
        settings = dict(control,intercept_speed=21.6/(544*DT))
        if 'meet' in request:
            raised = [[*item[:6],item[6]+height,*item[7:]] for height in (.065,.05,.035,.02,0.) for item in profiles[:7]]
            raised.sort(key=lambda item:abs(item[6]-.052))
            if abs(request['drift']@frame(request['bearing'])[1])>.75:
                raised = [[*item[:7],item[7]+.018,*item[8:]] for item in raised[:10]]+raised
            best = None
            for speed in (4.83,4.89,4.96):
                try:
                    candidate,stress = search(root,request,method,dict(settings,intercept_speed=speed),raised)
                except ValueError as error:
                    if str(error)!='Invalid approach or departure':
                        raise
                    continue
                if candidate is not None and (best is None or stress['feasible']>best[1]['feasible']):
                    best = candidate,stress
                    if stress['feasible']==9:
                        break
            if best is None:
                return None,None
            best[0]['elapsed_ms'] = (perf_counter()-begin)*1000.
            return best
        result,forecast = search(root,request,method,settings,profiles)
        if control.get('approach_mode')=='balanced' and (result is None or forecast['feasible']<9):
            for mode in ('early','standard'):
                fallback = dict(settings,approach_mode=mode)
                alternative,stress = search(root,request,method,fallback,profiles)
                if alternative is not None and (result is None or stress['feasible']>forecast['feasible']):
                    result,forecast,settings = alternative,stress,fallback
                    forecast['fallback'] = mode
                    if stress['feasible']==9:
                        break
        if not control.get('rebound') or result is None:
            return result,forecast
        if control.get('sphere_diameters'):
            if forecast['feasible']==9 or control['sphere_diameters'][0]==DIAMETERS[0]:
                return result,forecast
            raised = [[*item[:6],item[6]+.035,*item[7:]] for item in profiles[:21]]
            for speed in (4.83,4.89,4.96):
                alternative,stress = search(root,request,method,dict(settings,intercept_speed=speed),raised)
                if alternative is None:
                    continue
                if stress['feasible']>forecast['feasible']:
                    result,forecast = alternative,stress
                if stress['feasible']==9:
                    break
            result['elapsed_ms'] = (perf_counter()-begin)*1000.
            return result,forecast
        def risk(row):
            compact = row.get('compact',[])
            failures = len(compact)-sum(trial['valid'] for trial in compact)
            return (9-row['feasible'],failures,max((item['tip'] for item in compact),default=1.))
        forecast['heading_shift'] = 0.
        for degrees in (5.,-5.,10.,-10.):
            if risk(forecast)[:2]==(0,0):
                break
            shifted = dict(settings,heading_shift=np.deg2rad(degrees))
            try:
                candidate,stress = search(root,request,method,shifted,profiles[:21])
            except ValueError as error:
                if str(error)!='Invalid approach or departure':
                    raise
                continue
            if candidate is not None and risk(stress)<risk(forecast):
                result,forecast = candidate,stress
                forecast['heading_shift'] = degrees
        result['elapsed_ms'] = (perf_counter()-begin)*1000.
        return result,forecast
    best = None
    options = [(4.97,0.,1.),(4.9,-.025,1.),(5.1,-.025,1.),(4.9,.02,1.),(5.1,.02,1.),(5.3,-.04,1.)]
    options.extend((4.97,height,ratio) for ratio in (.90,1.10,.83,1.18) for height in (0.,.025,-.025))
    for speed,height,ratio in options:
        settings = dict(control,intercept_speed=speed,impact=[0.,0.,0.,0.,0.,height,0.],approach_ratio=ratio)
        result,forecast = search(root,request,method,settings,profiles)
        if result is None:
            continue
        forecast.update(speed=speed,height=height,ratio=ratio)
        if best is None or forecast['feasible']>best[1]['feasible']:
            best = result,forecast
        if forecast['feasible']==9:
            break
    if best is None:
        return None,None
    result,forecast = best
    result['elapsed_ms'] = (perf_counter()-begin)*1000.
    return result,forecast


def evaluate(job):
    root,profiles,row,expanded = job
    request = {key:np.asarray(row[key]) for key in ('start','target','yaw','goal')}
    solve = portfolio if expanded else search
    result,forecast = solve(root,request,'P0',dict(phase_gain=.065),profiles)
    if result is None:
        return dict(scene=row['scene'],planning_ms=0.,feasible=0,attempts=0,reason='no admissible command')
    return dict(scene=row['scene'],planning_ms=result['elapsed_ms'],**forecast)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--power',type=int,default=8)
    parser.add_argument('--expanded',action='store_true')
    args = parser.parse_args()
    profiles = choices(args.power)
    if args.expanded:
        seed = read(args.root/'robust-8.json')
        common = [row['profile'] for row in seed if row['feasible']==9]
        profiles = [profiles[0],*common,*profiles[1:]]
    requests = read(args.root/'direct/requests.json')
    with ProcessPoolExecutor(6) as pool:
        rows = []
        for row in pool.map(evaluate,[(args.root,profiles,request,args.expanded) for request in requests]):
            print(row['scene'],row['feasible'],row['attempts'],round(row['planning_ms']),flush=True)
            rows.append(row)
    name = 'expanded' if args.expanded else 'robust'
    write(args.root/f'{name}-{args.power}.json',rows)


if __name__=='__main__':
    main()
