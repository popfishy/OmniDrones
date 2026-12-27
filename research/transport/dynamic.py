"""Offline MINCO warm start, reduced collocation and independent endpoint replay."""

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, make_interp_spline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from omni_drones.planning.net_attachment import profile, payload_mass, TIP_WARNING
from omni_drones.planning.net_dynamics import CORNERS, EDGES
from omni_drones.planning.net_minco import DynamicProblem, Problem, Solver, sample
from research.common.runtime import write
from research.transport.mission import norm
from research.transport.prediction import rollout_function, calibration_folders, fit_basis, inputs, load_scene, predict, projection, support_minimum


def collocation(plan, seconds):
    values = sample(plan['coeff'],plan['durations'],seconds)
    position, velocity, acceleration = values[:,:,:3].transpose(1,0,2)
    total = acceleration + [0.,0.,9.81]
    axis = total/norm(total)[:,None]
    if plan.get('projected',False):
        axis[:,:2] *= plan['bank']
        axis /= norm(axis)[:,None]
    turn = np.cross([0.,0.,1.],axis)
    angle = np.arctan2(norm(turn),axis[:,2])
    rotation = Rotation.from_rotvec(turn*(angle/np.maximum(norm(turn),1e-14))[:,None]).as_matrix()
    grid = np.r_[0.,plan['durations'].cumsum()]
    index = np.clip(np.searchsorted(grid,seconds)-1,0,len(grid)-2)
    phase = ((seconds-grid[index])/plan['durations'][index]).clip(0.,1.)[:,None]
    blend = phase**3*(10-15*phase+6*phase**2)
    modal = np.pad(plan['modal'],((1,1),(0,0)))
    amplitudes = modal[index]*(1.-blend)+modal[index+1]*blend
    shape = plan['shape']
    deformation = .001*(amplitudes@plan['basis'].T).reshape(-1,36,3)
    deformation -= deformation.mean(1,keepdims=True)
    body = np.broadcast_to(shape,(len(seconds),*shape.shape)).copy()
    body[:,:36] += deformation
    coordinates = body@rotation.transpose(0,2,1)
    center = np.average(coordinates,axis=1,weights=plan['weights'])
    arms = coordinates-center[:,None]
    def rate(field):
        return np.gradient(field,seconds,axis=0,edge_order=2)
    def second(field):
        return rate(rate(field))
    momentum = (plan['weights'][None,:,None]*np.cross(arms,rate(arms))).sum(1)
    internal = values[:,0,3:].reshape(-1,4,3)
    force = internal-internal.mean(1,keepdims=True)+plan['weights'].sum()*(total+second(center))[:,None]/4
    if plan.get('projected',False):
        force = project_moment(arms[:,CORNERS],force,rate(momentum))
    moment = np.cross(arms[:,CORNERS],force).sum(1)-rate(momentum)
    corners = coordinates[:,CORNERS]+position[:,None]
    tips = corners + force/profile(plan).stiffness
    drive = second(tips)+[0.,0.,9.81]
    direction = force+.06*drive
    direction /= norm(direction)[...,None]
    carriers = tips+.915*direction+[0.,0.,.06]
    commands = np.stack((carriers,rate(carriers),second(carriers)),1)
    thrust = 2.*(commands[:,2]+[0.,0.,9.81])+force+.06*(drive+commands[:,2]+[0.,0.,9.81])
    return dict(reference=values[:,:,:3],force=force,moment=moment,tips=tips,corners=corners,arms=arms,deformation=deformation,
                direction=direction,commands=commands,thrust=thrust,normal=axis,position=position,
                edge=norm(coordinates[:,EDGES[:,0]]-coordinates[:,EDGES[:,1]]))


def reconstruct(plan, seconds):
    bounds = np.r_[0.,plan['durations'].cumsum()]
    grid = np.r_[np.concatenate([np.linspace(first,last,16,endpoint=False)
                                for first,last in zip(bounds,bounds[1:])]),bounds[-1]]
    coarse = collocation(plan,grid)
    fields = {key:make_interp_spline(grid,coarse[key],k=5)(seconds)
              for key in ('force','tips','corners','normal','edge','direction','deformation')}
    reference = sample(plan['coeff'],plan['durations'],seconds)[:,:,:3]
    fields.update(position=reference[:,0],reference=reference)
    curve = make_interp_spline(grid,coarse['commands'][:,0],k=5)
    fields['commands'] = np.stack([curve(seconds,order) for order in range(3)],1)
    direction = fields['direction']
    direction /= norm(direction)[...,None]
    arms = make_interp_spline(grid,coarse['arms'],k=5)
    body = arms(seconds)
    torque = (plan['weights'][None,:,None]*np.cross(body,arms(seconds,2))).sum(1)
    fields['moment'] = np.cross(body[:,CORNERS],fields['force']).sum(1)-torque
    tip_acc = make_interp_spline(grid,coarse['tips'],k=5)(seconds,2)
    fields['thrust'] = 2.06*(fields['commands'][:,2]+[0.,0.,9.81])+fields['force']+.06*(tip_acc+[0.,0.,9.81])
    return fields


def screen(plan, fields, seconds):
    def rate(field):
        return np.gradient(field,seconds,axis=0,edge_order=2)
    thrust = fields['thrust']
    up = thrust/norm(thrust)[...,None]
    carriers = fields['commands'][:,0]
    pairs = np.triu_indices(4,1)
    def separation(points):
        return norm(points[:,pairs[0]]-points[:,pairs[1]]).min()
    cable_start = fields['tips']
    cable_end = carriers-[0.,0.,.06]
    left = cable_start[:,pairs[0]]-cable_start[:,pairs[1]]
    right = cable_end[:,pairs[0]]-cable_end[:,pairs[1]]
    axis = left/norm(left)[...,None]
    separation_bound = np.minimum(norm(left),(axis*right).sum(-1))
    for offset in (cable_end[:,pairs[0]]-cable_start[:,pairs[1]],cable_start[:,pairs[0]]-cable_end[:,pairs[1]]):
        separation_bound = np.minimum(separation_bound,(axis*offset).sum(-1))
    area = np.cross(fields['corners'][:,1]-fields['corners'][:,0],fields['corners'][:,2]-fields['corners'][:,0])
    tension = norm(fields['force'])
    knot = sample(plan['coeff'],plan['durations'],np.r_[0.,plan['durations'].cumsum()])
    stats = dict(converged=bool(plan['converged']),duration=seconds[-1],iterations=int(plan['iterations']),
                 elapsed=float(plan['elapsed']),outer=plan['history'].tolist(),peak_speed=norm(fields['reference'][:,1]).max(),
                 peak_acc=norm(fields['reference'][:,2]).max(),max_force=tension.max(),min_force=tension.min(),
                 slew=abs(rate(tension)).max(),direction_rate=norm(rate(fields['direction'])).max(),
                 tilt=np.arccos(up[:,:,2].clip(-1.,1.)).max(),rate=norm(rate(up)).max(),thrust=norm(thrust).max(),
                 moment=norm(fields['moment']).max(),edge_error=abs(fields['edge']-.25).max(),
                 floor=fields['position'][:,2].min(),clearance=([35.,30.,14.]-abs(carriers)).min(),
                 spacing=separation(carriers),cable_gap=separation_bound.min(),order=area[:,2].max(),
                 knot_error=abs(knot[:,0,:3]-plan['knots'][:,0,:3]).max(),endpoint=abs(knot[[0,-1],1:,:3]).max())
    upper = dict(max_force=profile(plan).allocation_limit,slew=18.,direction_rate=6.,tilt=1.05,rate=6.,thrust=.85*56.1795,
                 moment=.1,edge_error=.40,order=0.,knot_error=1e-5,endpoint=1e-5)
    lower = dict(min_force=.01,spacing=.60,floor=1.,clearance=5.,cable_gap=.04)
    stats['rejected'] = [key for key,limit in upper.items() if not stats[key]<=limit]
    stats['rejected'] += [key for key,limit in lower.items() if not stats[key]>=limit]
    if not stats['converged']:
        stats['rejected'].append('solver')
    return stats


def project_moment(arms, forces, torque):
    relative = arms-arms.mean(1,keepdims=True)
    gram = np.eye(3)*np.sum(relative**2,axis=(1,2))[:,None,None]-relative.transpose(0,2,1)@relative
    correction = torque-np.cross(arms,forces).sum(1)
    multiplier = np.linalg.solve(gram,correction[...,None])[...,0]
    return forces+np.cross(multiplier[:,None],relative)


def redistribute(arms, forces, torque, interval, iterations=40, limit=1.8):
    mean = forces.mean(1,keepdims=True)
    for _ in range(iterations):
        tension = norm(forces)
        excess = .012*np.logaddexp(0.,(tension-(limit-.03))/.012)
        descent = forces*(excess/np.maximum(tension,1e-9))[...,None]
        updated = forces-gaussian_filter1d(descent,.07/interval,axis=0)
        forces = project_moment(arms,updated-updated.mean(1,keepdims=True)+mean,torque)
    return forces


def balanced_reference(plan, seconds):
    grid = np.linspace(0.,seconds[-1],int(np.ceil(seconds[-1]/.016))+1)
    coarse = reconstruct(plan,grid)
    phase = np.minimum(np.minimum(grid,grid[-1]-grid)/plan.get('settling',.95),1.)
    blend = phase**4*(35.-84.*phase+70.*phase**2-20.*phase**3)
    vertical = np.array([0.,0.,1.])
    bank = float(plan.get('bank',1.))
    width = plan.get('attitude_filter',.1 if bank!=1. else .18)
    axis = gaussian_filter1d(coarse['normal'],width/grid[1],axis=0,mode='nearest')
    if plan.get('bank_lead'):
        axis = CubicSpline(grid,axis)(np.minimum(grid+plan['bank_lead'],grid[-1]))
    if not plan.get('projected',False):
        axis[:,:2] *= bank
    axis = vertical+(axis-vertical)*blend[:,None]
    axis /= norm(axis)[:,None]
    angular = np.cross([0.,0.,1.],axis)
    angle = np.arctan2(norm(angular),axis[:,2])
    rotation = Rotation.from_rotvec(angular*(angle/np.maximum(norm(angular),1e-14))[:,None]).as_matrix()
    geometry = np.broadcast_to(plan['shape'],(len(grid),*plan['shape'].shape)).copy()
    geometry[:,:36] += blend[:,None,None]*gaussian_filter1d(coarse['deformation'],.18/grid[1],axis=0,mode='nearest')
    if 'turn_span' in plan:
        advance, width, amplitude = plan['turn_span']
        centers = plan['durations'].cumsum()[[2,14]] - advance
        opening = np.exp(-.5*((grid[:,None]-centers)/width)**2).sum(1)*blend
        extent = float(plan.get('span_radius',.625))
        geometry[:,:36,1] += amplitude*opening[:,None]*plan['shape'][None,:36,1]/extent
    if 'corner_relief' in plan:
        relief = plan['corner_relief']*blend[:,None]
        geometry[:,CORNERS,2] += relief-relief.mean(1,keepdims=True)
    body = geometry@rotation.transpose(0,2,1)
    center = np.average(body,axis=1,weights=plan['weights'])
    arms = body-center[:,None]
    def second(value):
        return make_interp_spline(grid,value,k=5)(grid,2)
    angular_rate = (plan['weights'][None,:,None]*np.cross(arms,second(arms))).sum(1)
    raw = coarse['force']
    internal = gaussian_filter1d(raw-raw.mean(1,keepdims=True),.18/grid[1],axis=0,mode='nearest')
    preload = plan['knots'][0,0,3:].reshape(4,3)
    internal = preload+(internal-preload)*blend[:,None,None]
    if bank!=1. or plan.get('rotate_preload',False):
        rotated = preload@rotation.transpose(0,2,1)
        internal = (.35*internal+.65*rotated)*(1.+(plan.get('preload_scale',.85)-1.)*blend[:,None,None])
    common = plan['weights'].sum()*(coarse['reference'][:,2]+[0.,0.,9.81]+second(center))/4
    forces = project_moment(arms[:,CORNERS],internal+common[:,None],angular_rate)
    if bank!=1.:
        forces = redistribute(arms[:,CORNERS],forces,angular_rate,grid[1],int(plan.get('redistribution_steps',40)),
                              profile(plan).allocation_limit)
    corners = coarse['position'][:,None]+body[:,CORNERS]
    tips = corners+forces/profile(plan).stiffness
    cable_load = forces+.06*(second(tips)+[0.,0.,9.81])
    cable_load = gaussian_filter1d(cable_load,plan.get('cable_filter',.12)/grid[1],axis=0,mode='nearest')
    equilibrium_force = forces[0]+.06*9.81*vertical
    if 'cable_settling' in plan:
        phase = np.minimum(np.minimum(grid,grid[-1]-grid)/plan['cable_settling'],1.)
        blend = phase**4*(35.-84.*phase+70.*phase**2-20.*phase**3)
    cable_load = equilibrium_force+blend[:,None,None]*(cable_load-equilibrium_force)
    direction = cable_load/norm(cable_load)[...,None]
    carriers = tips+.915*direction+[0.,0.,.06]
    zero = np.zeros_like(carriers[0])
    rest = [(1,zero),(2,zero)]
    curve = make_interp_spline(grid,carriers,k=5,bc_type=(rest,rest))
    fields = dict(commands=np.stack([curve(seconds,order) for order in range(3)],1),
                  reference=sample(plan['coeff'],plan['durations'],seconds)[:,:,:3])
    fields['position'] = fields['reference'][:,0]
    for key,values in dict(tips=tips,force=forces,direction=direction,normal=axis,corners=corners,
                           edge=norm(body[:,EDGES[:,0]]-body[:,EDGES[:,1]])).items():
        fields[key] = make_interp_spline(grid,values,k=5)(seconds)
    fields['direction'] /= norm(fields['direction'])[...,None]
    tip_acc = make_interp_spline(grid,tips,k=5)(seconds,2)
    fields['thrust'] = 2.06*(fields['commands'][:,2]+[0.,0.,9.81])+fields['force']+.06*(tip_acc+[0.,0.,9.81])
    arm_curve = make_interp_spline(grid,arms,k=5)
    lever = arm_curve(seconds)
    torque = (plan['weights'][None,:,None]*np.cross(lever,arm_curve(seconds,2))).sum(1)
    fields['moment'] = np.cross(lever[:,CORNERS],fields['force']).sum(1)-torque
    fields['balance'] = fields['force'].sum(1)-plan['weights'].sum()*(fields['reference'][:,2]+[0.,0.,9.81]
                        +make_interp_spline(grid,center,k=5)(seconds,2))
    fields['rope_error'] = np.cross(fields['direction'],fields['force']+.06*(tip_acc+[0.,0.,9.81]))
    fields['chord'] = fields['commands'][:,0]-fields['tips']-[0.,0.,.06]
    return fields


def replay(root, scene, fields, seconds, return_trace=False):
    _,trace,origin,contact,config = scene
    state = inputs(trace,origin,contact,config['ms'],4,True)[0][549]
    ticks = int(seconds[-1]/.008)
    clock = np.arange(ticks*16)*.0005
    tips = fields['tips']-fields['tips'][0]
    curve = CubicSpline(seconds,tips.reshape(len(seconds),12))
    command = np.zeros((ticks*16,36))
    command[:,:12] = curve(clock)+state[216:228]
    command[:,12:24] = curve(clock,1)
    actual = predict(rollout_function(root, config),state,command.reshape(ticks,16,36),config,True,projection(np.empty((108,0))))
    if return_trace:
        return actual
    expected = CubicSpline(seconds,fields['position'])(clock[15::16])
    error = norm(actual[:,:3]-expected+fields['position'][0]-trace[549,:3])
    failure = np.flatnonzero((actual[:,13:17].max(1)>.12)|(actual[:,17]>.045))
    end = failure[0]+1 if len(failure) else ticks
    return dict(tip=actual[:end,13:17].max(),force=actual[:end,18].max(),depth=actual[:end,17].max(),
                first=end*.008 if len(failure) else None,net_rmse=np.sqrt((error[:end]**2).mean()),
                relative_xy=norm(actual[:end,3:5]).max(),min_support=support_minimum(actual[:end]))


def command_replay(root, folder, substeps=(4,8)):
    from research.common.runtime import read
    stats = read(folder/'audit.json')
    mode = stats['mode']
    reference = np.load(folder/'reference.npz')
    _,trace,origin,contact,config = next(load_scene(calibration_folders(root,mode)[0]))
    initial = inputs(trace,origin,contact,2,4,False)[0][549]
    clock = reference['seconds']
    commands = reference['commands'].copy()
    commands[:,0] += trace[549,84:96].reshape(4,3)-commands[0,0]
    expected = reference['reference'][1:,0] - reference['reference'][0,0] + trace[549,:3]
    results = []
    for steps in substeps:
        times = np.arange((len(clock)-1)*steps)*(.008/steps)
        interpolated = CubicSpline(clock,commands.reshape(len(clock),36))(times).reshape(-1,steps,36)
        actual = predict(rollout_function(root, config),initial,interpolated,config,False,projection(np.empty((108,0))))
        failed = (actual[:,13:17].max(1)>.12)|(actual[:,17]>.045)
        if mode=='loaded':
            failed |= actual[:,19]<.10
            if actual.shape[1] > 20:
                failed |= actual[:,20]==0
        stop = int(failed.argmax())+1 if failed.any() else len(actual)
        error = norm(actual[:stop,:3]-expected[:stop])
        results.append(dict(ms=8/steps,first_failure_s=stop*.008 if failed.any() else None,
                            first_1_2s_tip=actual[:150,13:17].max(),
                            tip=actual[:stop,13:17].max(),peak_demand=actual[:stop,18].max(),
                            depth=actual[:stop,17].max(),support=actual[:stop,19].min(),
                            prefix_net_rmse=np.sqrt(np.mean(error**2)),max_error=error.max()))
    return results


def dilate(plan, scale):
    return dict(plan,durations=plan['durations']*scale,
                coeff=plan['coeff']/scale**np.arange(8)[None,:,None],
                knots=plan['knots']/scale**np.arange(3)[None,:,None],duration_scale=scale)


def retime_entry(binary, plan, entry_scale):
    scales = np.ones(len(plan['durations'])+1)
    scales[:5] = entry_scale
    return dict(retime_knots(binary,plan,scales),entry_scale=entry_scale)


def retime_knots(binary, plan, scales):
    duration = plan['durations']*(scales[1:]+scales[:-1])/2
    knots = plan['knots']/scales[:,None,None]**np.arange(3)[None,:,None]
    return solve_knots(binary,plan,duration,knots)


def solve_knots(binary, plan, duration, knots):
    solver = Solver(binary)
    try:
        coeff = solver.forward(duration,knots)
        solver.send([0])
    finally:
        solver.close()
    return dict(plan,durations=duration,coeff=coeff,knots=knots)


def retime_bends(binary, plan, centers, gains, width):
    grid = np.r_[0.,plan['durations'].cumsum()]
    phase = np.clip((grid[:,None]-grid[centers])/width,-1.,1.)
    clock = grid-.5*width*(phase+np.sin(np.pi*phase)/np.pi)@gains
    scale = 1.-np.cos(.5*np.pi*phase)**2@gains
    rate = (.5*np.pi/width)*np.sin(np.pi*phase)@gains
    if np.any(scale<=0.) or np.any(np.diff(clock)<=0.):
        raise ValueError('Bend retiming must preserve time order')
    knots = plan['knots']/scale[:,None,None]**np.arange(3)[None,:,None]
    knots[:,2] -= plan['knots'][:,1]*rate[:,None]/scale[:,None]**3
    result = solve_knots(binary,plan,np.diff(clock),knots)
    return dict(result,bend_centers=centers,bend_gains=gains,bend_width=width)


def bend_windows(route, durations, reference):
    bounds = np.r_[0.,durations.cumsum()]
    if route=='paper-circle':
        intervals = bounds[[[2,4],[5,9],[10,12]]]
    else:
        centers = np.array([2,3,4] if route=='spatial' else [3,9,15,21])
        halves = (bounds[1:]+bounds[:-1])/2
        intervals = np.stack((halves[centers-1],halves[centers]),axis=1)
    speed = norm(reference[:,1])
    normal = norm(np.cross(reference[:,1],reference[:,2]))/np.maximum(speed,.05)
    windows = []
    for begin,finish in np.round(intervals/.008).astype(int):
        start = begin+np.convolve(normal[begin:finish],np.ones(51),mode='valid').argmax()
        windows.append([start,speed[start:start+51].mean(),normal[start:start+51].mean()])
    return np.array(windows)


def optimize_bends(root, scene, route, plan, weak_turns=None):
    if route=='figure-eight':
        turns = [weak_turns] if weak_turns else [(gain,gain) for gain in (.084,.092,.096)]
        seeds = [retime_bends(root/'planner/minco',plan,[3,9,15,21],[first,.025,third,.025],2.65)
                 for first,third in turns]
        candidates = [dict(seed,bank=1.18,cable_filter=.1,bank_lead=lead,tracking_correction=.20)
                      for seed in seeds for lead in ((.030,) if weak_turns else (.030,.040))]
    elif route=='spatial':
        candidates = [dict(plan,bank_lead=lead,attitude_filter=width,preload_scale=1.,tracking_correction=.20)
                      for lead in (.02,.04) for width in (.09,.115)]
    else:
        candidates = [dict(plan,bank_lead=lead,attitude_filter=width,preload_scale=1.05)
                      for lead in (.01,.02) for width in (.065,.09)]
    feasible = []
    for candidate in candidates:
        total = candidate['durations'].sum()
        clock = np.minimum(np.arange(int(np.ceil(total/.008))+1)*.008,total)
        fields = balanced_reference(candidate,clock)
        metrics = screen(candidate,fields,clock)
        if metrics['rejected'] or norm(fields['rope_error']).max()>.1:
            continue
        actual = replay(root,scene,fields,clock,True)
        stretch = actual[:,13:17].max()
        if stretch>=TIP_WARNING or actual[:,17].max()>.045 or support_minimum(actual)<.1:
            continue
        reference = fields['reference']
        windows = bend_windows(route,candidate['durations'],reference)
        error = actual[:,:3]-reference[1:len(actual)+1,0]+reference[0,0]-scene[1][549,:3]
        drift = norm(actual[:,3:5])
        slip = norm(np.gradient(actual[:,3:6],.008,axis=0))
        recovery = norm(error[-1])+slip[-1]
        snap = np.gradient(np.gradient(reference[:,2],.008,axis=0),.008,axis=0)
        score = (8.*max(0.,3.18-windows[:,1].min())+2.*max(0.,4.41-windows[:,2].min())
                 +.025*total+1e-6*np.mean(norm(snap)**2)+np.sqrt(np.mean(norm(error)**2))
                 +drift.max()+.2*slip.max()+.2*recovery+2.*stretch+.02*metrics['max_force'])
        feasible.append((score,candidate,windows))
    if not feasible:
        raise ValueError('No safe bend refinement in full-order screening')
    score,best,windows = min(feasible,key=lambda item:item[0])
    return dict(best,bend_score=score,bend_windows=windows)


def refine(root, original, folder, calibration=None, preload_scale=None, relief=False, attitude_filter=None, trim_bank=False,
           duration_scale=1., entry_scale=1., turn_delay=0., optimize=False, weak_turns=None, turn_span=None,
           turn_bank=None):
    from research.common.runtime import read
    previous = read(original/'audit.json')
    plan = dict(np.load(original/'plan.npz'))
    plan['elapsed'] = float(plan['elapsed'])
    mode = previous['mode']
    level = previous['level']
    if turn_delay and previous['route']=='spatial':
        if (mode!='loaded' or level!=2 or previous['rejected'] or 'reversal_delay' in plan
                or not 0.<turn_delay<=.04 or entry_scale!=1. or duration_scale!=1.):
            raise ValueError('Require a screened loaded spatial L2 reference')
        scales = np.ones(7)
        scales[3:5] += turn_delay
        plan = retime_knots(root/'planner/minco',plan,scales)
        plan['reversal_delay'] = turn_delay
    elif turn_delay:
        if (previous['route']!='figure-eight' or level!=2 or not plan['converged'] or previous['rejected']
                or 'turn_delay' in plan or duration_scale!=1. or not 0.<turn_delay<=.07):
            raise ValueError('Turn retiming requires a screened L2 figure-eight')
        scales = np.ones(25)
        scales[:6] -= np.array([1.,1.,1.,1.,.75,.25])*(.025 if mode=='empty' else .01)
        scales[6:13] += turn_delay*np.array([.25,.75,1.,1.,1.,.75,.25])
        scales[17:] += turn_delay*np.array([.08,.32,.68,.92,1.,1.,1.,1.])
        if entry_scale!=1.:
            if mode!='loaded' or not 1.<=entry_scale<=1.04:
                raise ValueError('Loaded figure-eight entry scale must be in [1,1.04]')
            scales[:6] = 1.+np.array([1.,1.,1.,1.,.75,.25])*(entry_scale-1.)
        plan = retime_knots(root/'planner/minco',plan,scales)
        plan['turn_delay'] = turn_delay
        plan['entry_scale'] = scales[0]
    elif entry_scale!=1.:
        if ((mode,previous['route'],level)!=('loaded','paper-circle',2) or not plan['converged']
                or not plan.get('projected') or not 1.<entry_scale<=1.04 or duration_scale!=1.
                or any(key in plan for key in ('entry_scale','duration_scale','corner_relief'))):
            raise ValueError('Entry retiming requires an unmodified loaded L2 circle solve')
        plan = retime_entry(root/'planner/minco',plan,entry_scale)
    if duration_scale!=1.:
        if mode=='empty':
            if ((previous['route'],level)!=('figure-eight',2) or previous['rejected']
                    or not 1.<duration_scale<=3.5/3.):
                raise ValueError('Dilation requires a screened L2 empty figure-eight')
            level = 1
        elif (not plan['converged'] or not plan.get('projected') or 'corner_relief' in plan
              or 'duration_scale' in plan or not 1.<duration_scale<=1.08):
            raise ValueError('Require a converged projected loaded solve before retiming')
        plan = dilate(plan,duration_scale)
    if attitude_filter is not None:
        if not .05<=attitude_filter<=.30:
            raise ValueError('Attitude smoothing must be between .05 and .30 s')
        plan['attitude_filter'] = attitude_filter
    if previous['route']=='paper-circle' and previous['level']>=2 and mode=='empty':
        plan['rotate_preload'] = True
    if preload_scale is not None:
        if mode=='loaded' and previous['route']=='brake-line':
            plan['rotate_preload'] = True
        if not (plan.get('rotate_preload') or plan.get('bank',1.)!=1.) or not .85<=preload_scale<=1.1:
            raise ValueError('Expected a rotated preload in [0.85,1.1]')
        plan['preload_scale'] = preload_scale
    if previous['route']=='spatial':
        plan['settling'] = .65
        if plan.get('corridor_margin'):
            plan['cable_settling'] = .45
        if mode=='loaded':
            plan['redistribution_steps'] = 160
    if turn_span:
        if (previous['route']!='figure-eight' or mode!='loaded' or level!=2 or previous['rejected']
                or 'bend_gains' not in plan or 'turn_span' in plan or not 0.<turn_span[2]<=.08
                or not .16<=turn_span[1]<=.6 or not 0.<=turn_span[0]<=.6):
            raise ValueError('Opening requires screened retimed L2 figure-eight and bounded span')
        plan['turn_span'] = np.array(turn_span)
        plan['span_radius'] = np.max(abs(plan['shape'][CORNERS,1]))
    elif turn_bank is not None:
        if (previous['route']!='figure-eight' or mode!='loaded' or level!=2 or previous['rejected']
                or 'bend_gains' not in plan or not 1.<turn_bank<=1.25):
            raise ValueError('Bank adjustment requires a screened retimed L2 figure-eight')
        plan['bank'] = turn_bank
    elif previous['route']=='figure-eight':
        plan['cable_filter'] = .105
    if previous['route']=='paper-circle' and level==4 and mode=='loaded':
        plan['settling'] = .85
    scene = next(load_scene(calibration_folders(calibration or root,mode)[0]))
    if profile(plan)!=profile(scene[-1]) or not np.isclose(plan['weights'].sum(),.4+payload_mass(scene[-1])):
        raise ValueError('Reference physics differs from calibration')
    if optimize:
        if (previous['route'] not in ('paper-circle','spatial','figure-eight') or previous['rejected']
                or mode!='loaded' or level!=2 or not plan.get('projected') or 'bend_score' in plan
                or scene[-1].get('contact_model')!='smooth' or previous.get('contact_model')!='smooth'):
            raise ValueError('Require a screened smooth loaded L2 turning reference')
        plan = optimize_bends(root,scene,previous['route'],plan,weak_turns)
    seconds = np.linspace(0.,plan['durations'].sum(),int(np.ceil(plan['durations'].sum()*2000))+1)
    if trim_bank:
        if not plan.get('projected') or not plan['converged']:
            raise ValueError('Bank refinement requires a converged moment-projected plan')
        candidates = []
        best = float(plan['bank'])
        for spacing in (.02,.005):
            for bank in best+np.arange(-2,3)*spacing:
                if any(previous_bank==bank for previous_bank,_ in candidates):
                    continue
                fields = balanced_reference(dict(plan,bank=bank),seconds)
                candidates.append([bank,norm(fields['force']).max()])
            best = min(candidates,key=lambda row:row[1])[0]
        plan['bank_search'] = np.array(candidates)
        plan['bank'] = best
    fields = balanced_reference(plan,seconds)
    if relief:
        if mode!='loaded' or not plan['converged'] or 'corner_relief' in plan:
            raise ValueError('Corner relief requires a converged loaded plan before correction')
        grid = np.linspace(0.,seconds[-1],int(np.ceil(seconds[-1]/.016))+1)
        plan['corner_relief'] = np.zeros((len(grid),4))
        for iteration in range(6):
            baseline = replay(root,scene,fields,seconds,True)
            if baseline[:,17].max()>.045 or support_minimum(baseline)<.1:
                raise ValueError('Unsafe contact in baseline replay')
            stretch = baseline[:,13:17]
            if iteration and stretch.max()<=.114:
                break
            threshold = .099 if iteration else .094
            envelope = gaussian_filter1d(np.maximum(stretch-threshold,0.),.16/.008,axis=0)
            plan['corner_relief'] -= CubicSpline((np.arange(len(baseline))+1)*.008,envelope)(grid)
            fields = balanced_reference(plan,seconds)
    stats = screen(plan,fields,seconds)
    stats['replay'] = replay(root,scene,fields,seconds)
    if optimize or turn_span or turn_bank is not None:
        stats['bend_windows'] = plan['bend_windows'].tolist()
        stats['bend_score'] = float(plan['bend_score'])
        if stats['replay']['tip']>=TIP_WARNING:
            stats['rejected'].append('tip_warning')
    stats.update(balance=norm(fields['balance']).max(),rope=norm(fields['rope_error']).max(),
                 chord_error=abs(norm(fields['chord'])-.915).max(),
                 endpoint_mismatch=norm(fields['chord']-.915*fields['direction']).max(),
                 end_velocity=norm(fields['commands'][[0,-1],1]).max(),
                 end_acceleration=norm(fields['commands'][[0,-1],2]).max())
    for key,limit in dict(balance=.1,rope=.1,end_velocity=.01,end_acceleration=.1,chord_error=.005,endpoint_mismatch=.02).items():
        if not stats[key]<=limit:
            stats['rejected'].append(key)
    if stats['replay']['first'] or stats['replay']['net_rmse']>.1 or (mode=='loaded' and stats['replay']['min_support']<.1):
        stats['rejected'].append('full_order')
    stats.update(source=str(original),mode=mode,route=previous['route'],level=level,scope='offline only',gradients=previous['gradients'])
    stats['shared_nodes'] = scene[-1].get('shared_nodes',False)
    stats['contact_model'] = scene[-1].get('contact_model','legacy')
    folder.mkdir(parents=True)
    np.savez(folder/'plan.npz',**plan)
    write(folder/'audit.json',stats)
    clock = np.arange(0.,seconds[-1],.008)
    np.savez_compressed(folder/'reference.npz',seconds=clock,**{key:CubicSpline(seconds,fields[key])(clock)
                        for key in ('commands','force','normal','reference','direction','thrust')})
    print(folder.name, stats['rejected'], flush=True)


def plan_route(root, mode, route, level, folder, count, calibration=None, bank=1.09, bend_floor=0., reserve=0.,
               modal_scale=1., lean_ratio=0., payload_corridor=False, window_target=False, bank_smoothing=False,
               tracking_margin=False, corner_margin=0., bridge_corridor=False, corridor_margin=0.):
    source = calibration or root
    folders = calibration_folders(source,mode)
    basis,_ = fit_basis(folders,count)
    scene = next(load_scene(folders[0]))
    trace = scene[1][499:550]
    nodes = trace[:,96:204].mean(0).reshape(36,3)
    payload = (trace[:,6:9]-trace[:,:3]).mean(0) if mode=='loaded' else None
    binary = root/'planner/minco'
    connector = profile(scene[-1])
    mass = payload_mass(scene[-1])
    baseline = Problem(binary,route,level,round(.4+mass,6),nodes[CORNERS],True,connector=connector)
    try:
        warm = baseline.solve()
    finally:
        baseline.solver.close()
    folder.mkdir(parents=True)
    np.savez(folder/'warm.npz',**warm)
    problem = DynamicProblem(binary,route,level,nodes,payload,warm,basis,bank,bend_floor,reserve,lean_ratio,connector,mass)
    problem.payload_corridor = payload_corridor
    problem.tracking_margin = tracking_margin
    problem.corridor_margin = corridor_margin
    problem.window_target = window_target
    problem.corner_margin = corner_margin
    problem.bridge_corridor = bridge_corridor
    problem.bank_smoothing = bank_smoothing
    measured = trace[:,48:60].reshape(-1,4,3).mean(0)
    problem.states[[0,-1],0,3:] = (measured-measured.mean(0)).ravel()
    try:
        rng = np.random.default_rng(7341)
        errors = []
        for _ in range(10):
            point = problem.initial + rng.normal(0.,.003,len(problem.initial))
            direction = rng.normal(size=len(point))
            direction[len(problem.times)+18*(len(problem.times)-1):] *= modal_scale
            _,gradient = problem.evaluate(point)
            delta = direction*1e-6
            finite = (problem.evaluate(point+delta)[0]-problem.evaluate(point-delta)[0])/2e-6
            errors.append(abs(finite-gradient@direction)/max(1.,abs(finite),abs(gradient@direction)))
        plan = problem.solve(modal_scale)
        plan['attachment_profile'] = scene[-1].get('attachment_profile','A')
        plan['modal_scale'] = modal_scale
        if payload_corridor:
            plan['payload_corridor'] = True
        if tracking_margin:
            plan['tracking_margin'] = True
        if corridor_margin:
            plan['corridor_margin'] = corridor_margin
        if window_target:
            plan['window_target'] = True
        if bank_smoothing:
            plan['bank_smoothing'] = True
        plan['bend_floor'] = bend_floor
        plan['reserve'] = reserve
        if corner_margin:
            plan['corner_margin'] = corner_margin
        if bridge_corridor:
            plan['bridge_corridor'] = True
        if lean_ratio:
            plan['lean_ratio'] = lean_ratio
        if problem.projected:
            plan['projected'] = True
        if problem.bank!=1. or plan.get('projected'):
            plan['bank'] = problem.bank
    finally:
        problem.solver.close()
    np.savez(folder/'plan.npz',**plan)
    seconds = np.linspace(0.,plan['durations'].sum(),int(np.ceil(plan['durations'].sum()*2000))+1)
    fields = reconstruct(plan,seconds)
    stats = screen(plan,fields,seconds)
    stats['gradients'] = errors
    if max(errors)>1e-4:
        stats['rejected'].append('gradient')
    stats['replay'] = replay(root,scene,fields,seconds)
    if stats['replay']['first'] or stats['replay']['net_rmse']>.1 or (mode=='loaded' and stats['replay']['min_support']<.1):
        stats['rejected'].append('full_order')
    stats.update(mode=mode,route=route,level=level,scope='offline only',internal_modes=count)
    stats['shared_nodes'] = scene[-1].get('shared_nodes',False)
    stats['contact_model'] = scene[-1].get('contact_model','legacy')
    write(folder/'audit.json',stats)
    print(mode,route,level,stats,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('mode',choices=['empty','loaded'])
    parser.add_argument('route',choices=['brake-line','paper-circle','spatial','figure-eight'])
    parser.add_argument('level',type=int,choices=range(5))
    parser.add_argument('folder',type=Path)
    parser.add_argument('--modes',type=int,default=24)
    parser.add_argument('--refine',type=Path)
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--bank',type=float,default=1.09)
    parser.add_argument('--bend-floor',type=float,default=0.)
    parser.add_argument('--reserve',type=float,default=0.)
    parser.add_argument('--corner-margin',type=float,default=0.)
    parser.add_argument('--bridge-corridor',action='store_true')
    parser.add_argument('--lean-ratio',type=float,default=0.)
    parser.add_argument('--payload-corridor',action='store_true')
    parser.add_argument('--tracking-margin',action='store_true')
    parser.add_argument('--corridor-margin',type=float,default=0.)
    parser.add_argument('--window-target',action='store_true')
    parser.add_argument('--bank-smoothing',action='store_true')
    parser.add_argument('--modal-scale',type=float,default=1.)
    parser.add_argument('--preload-scale',type=float)
    parser.add_argument('--relief',action='store_true')
    parser.add_argument('--attitude-filter',type=float)
    parser.add_argument('--trim-bank',action='store_true')
    parser.add_argument('--duration-scale',type=float,default=1.)
    parser.add_argument('--entry-scale',type=float,default=1.)
    parser.add_argument('--turn-delay',type=float,default=0.)
    parser.add_argument('--optimize-bends',action='store_true')
    parser.add_argument('--weak-turns',nargs=2,type=float,metavar=('FIRST','THIRD'))
    parser.add_argument('--turn-span',nargs=3,type=float,metavar=('ADVANCE','WIDTH','METRES'))
    parser.add_argument('--turn-bank',type=float)
    args = parser.parse_args()
    if args.turn_bank is not None and (not args.refine or args.turn_span or args.optimize_bends or args.trim_bank):
        parser.error('Use --turn-bank separately on a retimed reference')
    if args.turn_span and (not args.refine or args.optimize_bends or args.turn_delay or args.duration_scale!=1.):
        parser.error('Use --turn-span with a retimed reference and no other timing changes')
    if args.weak_turns and (not args.optimize_bends or args.route!='figure-eight' or
                            not all(0.<gain<=.10 for gain in args.weak_turns)):
        parser.error('Weak turn compression requires --optimize-bends on a figure-eight, each in (0,.10]')
    if args.optimize_bends and (not args.refine or args.turn_delay or args.entry_scale!=1. or args.duration_scale!=1.
                                or args.relief or args.trim_bank or args.attitude_filter or args.preload_scale):
        parser.error('Bend optimization requires a screened --refine input without other adjustments')
    if args.bridge_corridor and (args.refine or (args.mode,args.route)!=('loaded','paper-circle') or args.level<1):
        parser.error('Bridge corridor requires a new loaded circle solve at L1 or above')
    if args.corner_margin and (args.refine or (args.mode,args.route,args.level)!=('loaded','paper-circle',3)
                               or not 0.<args.corner_margin<.1):
        parser.error('Extra per-corner headroom requires a new loaded L3 circle solve')
    if args.entry_scale!=1. and (not args.refine or args.mode!='loaded' or args.level!=2
                                  or not (args.route=='paper-circle' or (args.route=='figure-eight' and args.turn_delay))):
        parser.error('Entry retiming requires a loaded L2 circle or retimed figure-eight')
    if args.tracking_margin and not args.payload_corridor:
        parser.error('Tracking margin requires a loaded spatial payload corridor')
    if args.corridor_margin and (not args.tracking_margin or args.route!='spatial' or not 0.<args.corridor_margin<.20):
        parser.error('Corridor tightening requires a loaded spatial tracking margin in (0,.20) m')
    if args.bank_smoothing and (args.refine or args.route not in ('spatial','figure-eight')):
        parser.error('Bank smoothing requires a spatial or figure-eight solve')
    if args.window_target and (not args.bend_floor or args.route not in ('paper-circle','spatial','figure-eight')):
        parser.error('Window targeting requires a bend floor on a turning route')
    if args.payload_corridor and (args.refine or args.mode!='loaded' or (args.route!='spatial' and not args.bridge_corridor)):
        parser.error('Payload corridor requires a loaded spatial or bridge corridor solve')
    if args.duration_scale!=1. and (not args.refine or (args.mode=='empty' and (args.route,args.level)!=('figure-eight',1))):
        parser.error('Duration scaling requires a loaded refinement or an empty L1 figure-eight')
    if args.lean_ratio and (args.refine or args.mode!='loaded' or not 0.<args.lean_ratio<=1.):
        parser.error('Lean regularization needs a new loaded solve and a ratio in (0,1]')
    if not 0.<args.modal_scale<=1000. or (args.refine and args.modal_scale!=1.):
        parser.error('Modal scaling requires a new solve and (0,1000]')
    if args.reserve and (args.refine or args.mode!='loaded' or (args.level<2 and args.route!='figure-eight')
                         or not 0.<args.reserve<.3):
        parser.error('Mean force reserve requires a projected loaded solve and (0,.3) N')
    if args.bend_floor and (args.refine or args.route=='brake-line' or not 0.<args.bend_floor<=3.6):
        parser.error('A bend speed target requires a new curved reference and (0,3.6] m/s')
    if args.refine:
        refine(args.root,args.refine,args.folder,args.calibration,args.preload_scale,args.relief,args.attitude_filter,args.trim_bank,
               args.duration_scale,args.entry_scale,args.turn_delay,args.optimize_bends,args.weak_turns,args.turn_span,args.turn_bank)
    else:
        if args.preload_scale is not None or args.relief or args.attitude_filter is not None or args.trim_bank or args.turn_delay:
            parser.error('Preload, corner relief and attitude smoothing require --refine')
        plan_route(args.root,args.mode,args.route,args.level,args.folder,args.modes,args.calibration,args.bank,args.bend_floor,
                   args.reserve,args.modal_scale,args.lean_ratio,args.payload_corridor,args.window_target,args.bank_smoothing,
                   args.tracking_margin,args.corner_margin,args.bridge_corridor,args.corridor_margin)
