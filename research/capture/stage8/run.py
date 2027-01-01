"""One synchronous Isaac batch, independently sampled scenes and clocks."""

import argparse
from datetime import datetime
from time import perf_counter
from pathlib import Path
import shutil
import traceback

import numpy as np
import torch
from omegaconf import open_dict

from omni_drones import init_simulation_app
from omni_drones.controllers.continuous_pickup import ContinuousPickup
from omni_drones.controllers.net_transport import TransportControl
from omni_drones.planning.net_attachment import PROFILES
from omni_drones.planning.net_dynamics import CORNERS, REST, equilibrium
from omni_drones.utils.torch import quat_mul
from research.common.runtime import evaluation_config, read, save_csv, write
from research.capture.stage7.reference import DT, empty_brake
from research.capture.stage7.score import LiveScore, score, segment
from .scenarios import draw, DOMAINS, ROUTES, frame
from .plans import plan_case


def adjustments(args):
    return dict(clearance_mm=args.clearance,bend_gain=args.bend_gain,yield_mm=args.yield_mm,
                pitch_mm=args.pitch_mm,fast_pitch_mm=args.fast_pitch_mm,release_lead_ms=args.release_lead_ms,
                heave_gain=args.heave_gain,lift_lead_ms=args.lift_lead_ms,inward_mm=args.inward_mm,
                preview_hold=args.preview_hold,axial_gain=args.axial_gain,response_gain=args.response_gain,
                bow_mm=args.bow_mm,settle_gain=args.settle_gain,drop_limit=args.drop_limit)


def fixed_response(control):
    weights = control.get('response_weights')
    if (weights is None)!=('response_gain' not in control):
        raise ValueError('Fixed response requires both gain and weights')
    if weights is None:
        return None
    if np.shape(weights)!=(2,15) or not np.isfinite(weights).all():
        raise ValueError('Expected two finite 15-coefficient response filters')
    return dict(weights=weights)


def projected(samples, axes):
    local = samples.copy()
    for begin in (6,9,12):
        local[:,begin:begin+3] = samples[:,begin:begin+3]@axes.T
    return local


def host_trace(values):
    return np.concatenate([torch.stack(values[start:start+256]).cpu().numpy()
                           for start in range(0,len(values),256)])


def evaluate_case(slot, case, plan, data, samples, estimates, ms):
    horizon = plan['horizon']
    steps = 8//ms
    trace = data[:horizon,slot]
    raw = samples[:horizon*steps,slot]
    stopped = np.flatnonzero(raw[:,19])
    if len(stopped):
        raw = raw[:stopped[0]+1]
        trace = trace[:stopped[0]//steps+1]
    local = projected(raw, plan['frame'])
    local_case = dict(case,center=(case['center']@plan['frame'].T).tolist())
    if 'motion' in case:
        local_case['motion'] = np.asarray(case['motion'])@plan['frame'].T
        local[:,15:18] = raw[:,15:18]@plan['frame'].T
    config = dict(ms=ms,speed=case['speed'],stage=case['domain'])
    result = score(local_case,trace,local,estimates[:len(trace),slot],plan['reference'][1:],config,plan['mid'],plan['turns'])
    attained = np.flatnonzero(segment(local,ms)[3])
    captured = bool(result['timely'] and result['high_speed'] and len(attained) and not trace[:attained[0]//steps+1,26:36].any())
    low = ~local[attained[0]:,4].astype(bool) if len(attained) else np.zeros(0,dtype=bool)
    edges = np.diff(np.r_[0,low,0])
    runs = np.flatnonzero(edges<0)-np.flatnonzero(edges>0)
    relative = trace[:,6:9]-trace[:,:3]
    slide = np.linalg.norm(relative[attained[0]//steps:,:2],axis=1) if len(attained) else None
    result.update(slot=slot,captured=int(captured),reference_speed=case['speed'],yaw=case['yaw'],
                  support_losses=len(runs),longest_loss_ms=int(runs.max(initial=0)*ms),
                  slide_max=float(slide.max()) if slide is not None else None,
                  residual_rms=float(np.sqrt(np.mean(trace[:,49:61]**2))),
                  safety_filter=float(trace[:,46].mean()),fallback=float(trace[:,47].mean()),
                  support_loss_ms=int(result['late_low']*ms),horizon=horizon)
    if result['first_s'] is not None:
        onset = np.flatnonzero(trace[:,48]>.25)
        result['response_ms'] = float((onset[0]*DT-result['first_s'])*1000) if len(onset) else None
    else:
        result['response_ms'] = None
    if plan['turns'] and plan['turns'].get('rejected',False):
        if result['first_s'] is not None:
            raise RuntimeError('Contact in a withheld scene')
        result.update(reason='prediction',first_failure=1,passed=0,actual=0)
    return result


def replay(folder):
    config = read(folder/'config.json')
    cases = read(folder/'scenes.json')
    with np.load(folder/'trace.npz') as archive:
        data,raw,est = (archive[key] for key in ('data','samples','observer'))
    with np.load(folder/'scoring.npz') as archive:
        rows = []
        for slot,case in enumerate(cases):
            plan = {key:archive[f'{slot}-{key}'] for key in ('reference','frame','mid','horizon')}
            plan['turns'] = None if config['route']=='line' else {
                key:archive[f'{slot}-{key}'] for key in ('join','windows','corridor')}
            if f'{slot}-autonomous' in archive:
                plan['turns']['autonomous'] = bool(archive[f'{slot}-autonomous'])
            if f'{slot}-rejected' in archive:
                plan['turns']['rejected'] = bool(archive[f'{slot}-rejected'])
            rows.append(evaluate_case(slot,case,plan,data,raw,est,config['ms']))
    return rows


def setup(env, cases, axes):
    tensor = env.start.new_tensor
    shape = equilibrium(REST[CORNERS],80.,connector=PROFILES['D'])
    heights = np.array([case['height'] for case in cases])
    env.start.copy_(tensor([case['start'] for case in cases]))
    env.start[:,2] -= float(shape[:,2].mean())
    along,across = (REST[:,0]+.625)/1.25,(.625-REST[:,1])/1.25
    weights = np.stack([(1-along)*(1-across),along*(1-across),(1-along)*across,along*across])
    env.node_template[0].add_(tensor(shape-REST))
    env.node_template[0][:,:,2] += tensor(heights@weights)
    env.reset_templates[0][0][:,:,2] += tensor(heights)
    angle = tensor([case['yaw'] for case in cases])
    env.yaw[:] = angle[:,None,None]
    quaternion = tensor(np.zeros((len(cases),1,4)))
    quaternion[:,0,0],quaternion[:,0,3] = torch.cos(angle/2),torch.sin(angle/2)
    center = env.envs_positions[:,None]+tensor(env.cfg.task.origin)
    for positions,rotations,*_ in [env.node_template,*env.reset_templates]:
        positions.copy_(center+(positions-center)@axes)
        rotations.copy_(quat_mul(quaternion.expand_as(rotations),rotations))
    env.formation.copy_(env.formation@axes)
    env.hover_position.copy_(env.hover_position.mean(1,keepdim=True)+env.formation)
    env.hover_position[:,:,2] += tensor(heights)
    factors = tensor([case['physics'] for case in cases])
    env.contact_factors = factors[:,0:1],factors[:,1:2],factors[:,2:3,None]
    env.drone.KF.mul_(factors[:,3:4,None])
    for coefficient in (env.drone.tau_up,env.drone.tau_down):
        coefficient.copy_(1.-(1.-coefficient).pow(1./factors[:,4:5,None]))
    return tensor(heights)


@torch.no_grad()
def fly(cfg,args,cases,plans,folder,mission=None):
    from omni_drones.envs.transport.net_transport import NetTransport
    env = mission.environment(NetTransport,cfg) if mission else NetTransport(cfg)
    env.eval()
    env.contact_model = 'smooth'
    env.set_seed(args.base)
    tensor = env.start.new_tensor
    axes = tensor(np.stack([frame(case['yaw']) for case in cases] if mission else [plan['frame'] for plan in plans]))
    offsets = setup(env,cases,axes)
    controller = TransportControl(env,'sharing',.65,1.)
    controller.allocator.limit_unload_rate = True
    observer = ContinuousPickup('S4',[case['id'] for case in cases],controller.flight,env.group,env.max_episode_length,env.substeps)
    if getattr(args,'sensor_mode','16pt')=='12pt':
        observer.use_perimeter(read(args.sensor_calibration))
        controller.markers = controller.markers[:4]
    observer_cases = [{key:case[key] for key in ('id','speed','sensors','attitude')} for case in cases]
    observer.configure(observer_cases,axes,args.method)
    observer.compliance = getattr(args,'compliance','legacy')
    if mission:
        observer.impact_gain = args.impact_gain
        observer.recoil_gain = getattr(args,'recoil_gain',0.)
        observer.catch_relief = getattr(args,'catch_relief',False)
        observer.anticipatory = getattr(args,'anticipatory',False)
    observer.drop_limit = None
    observer.settle_gain = None
    observer.relief = tensor([plan['axial_gain'] for plan in plans]) if args.axial_gain or args.control.get('axial_gain') else None
    controller.observer = observer
    if args.video:
        env.sim.render()
    state = env.reset()
    assert not (env.released.any() or observer.age_ticks.any() or env.fail.any() or env.normal_memory.any())
    initial = env.command_position.clone()
    prefix = 0
    camera = None
    samples,history,estimates = [],[],[]
    forces = []
    previous = controller.corner_force.clone()
    unsafe = torch.zeros_like(env.released)

    def record_step():
        slew = (controller.corner_force-previous).abs().amax(1)/DT
        previous.copy_(controller.corner_force)
        unsafe.logical_or_(slew>18.001)
        failures = torch.cat((env.fail,controller.unsafe_attitude[:,None],unsafe[:,None]),1)
        samples.extend(env.contact_samples)
        if getattr(observer,'anticipatory',False):
            chord = observer.chord if observer.chord is not None else observer.chord_rate
            forces.append(torch.stack((env.group.coupling_force.norm(dim=-1),chord,
                                       observer.chord_rate,observer.unload_bound),-1))
        estimates.append(observer.metrics.clone())
        history.append(torch.cat((env.net_center,env.net_velocity,env.payload,env.velocity,env.normal,
            env.peaks[:,:9],env.spacing[:,None],slew[:,None],failures,controller.corner_force,
            env.drone.pos[:,:,2],observer.gate[:,None],controller.residual[:,None],observer.correction[:,None],
            controller.fallback[:,None],observer.response[:,None],observer.delta.flatten(1),
            observer.filtered,observer.extension.norm(dim=-1),observer.offset,observer.rate,
            controller.taut,controller.available_force),1))
        return failures
    print('RESET',env.net_center[0],env.attachment_error.max(),env.virtual_error.max(),flush=True)
    if mission:
        if getattr(args,'live_clock',False) and args.video:
            from research.transport.record import TransportCamera
            camera = TransportCamera(env,args,folder,None)
        plans = mission.prepare(env,cases,folder)
        if plans is None:
            start_time = env.sim.current_time
            observer.target = tensor(mission.hover_centers)
            positions = []
            env.transport_reference.zero_()
            env.transport_reference[:,0] = observer.target if observer.reduced is not None else env.net_center
            env.reference = env.transport_reference[:,0]
            env.planned_normal = tensor([0.,0.,1.]).expand(len(cases),3)
            env.planned_force = 1.4715*env.planned_normal[:,None].expand(-1,4,-1)
            from research.capture.autonomous.dynamic import hover_ticks
            for prefix in hover_ticks(mission.future,args.wall_clock):
                positions.append(env.drone.get_state()[...,:3].clone())
                env.command_position.copy_(initial)
                env.command_position[:,:,2] -= offsets*min(1.,prefix/300.)
                env.command_velocity.zero_()
                env.feedforward.zero_()
                state = env._step(state)
                failures = record_step()
                mission.approach.sample(prefix,[sample[:,12:15] for sample in env.contact_samples])
                mission.approach.deliver(prefix*DT)
                if camera:
                    camera.frame(prefix,bool(failures.any()))
            plans = mission.future.result()
            mission.executor.shutdown(wait=False)
            mission.dispatcher.positions.extend(positions)
            write(folder/'clock.json',dict(ticks=prefix,physics_s=env.sim.current_time-start_time,
                  intercept_wall_s=mission.screened_s,
                  ready_s=plans[0]['ready_s'],wall_s=perf_counter()-mission.start_clock,
                  displacement=(history[-1][:,6:9]-samples[0][:,12:15]).tolist()))
        if (not args.video and getattr(args,'map_mode',None)=='known' and getattr(args,'terrain',None)
                and all(plan['turns'].get('rejected') for plan in plans)):
            if mission.updates:
                mission.updates.close()
            print('NO LAUNCH',folder,len(plans),flush=True)
            return
        axes = tensor(np.stack([plan['frame'] for plan in plans]))
        observer.axes,observer.forward = axes,axes[:,0]
        observer.speed = tensor([plan['speed'] for plan in plans])
        env.max_episode_length = max(plan['horizon'] for plan in plans)
    observer.horizons = tensor([plan['horizon'] for plan in plans])
    if args.drop_limit or args.control.get('drop_limit'):
        observer.drop_limit = tensor([plan['drop_limit'] for plan in plans])
    if args.settle_gain or args.control.get('settle_gain'):
        observer.settle_gain = tensor([plan['settle_gain'] for plan in plans])
    horizon = env.max_episode_length
    def stack(key):
        return tensor(np.stack([plan[key][np.minimum(np.arange(horizon+41),plan['horizon'])] for plan in plans],1))
    command,path,force,normal,targets,ages = map(stack,('command','reference','force','normal','target','age'))
    observer.target = torch.zeros_like(targets[375])
    observer.target_age = ages[0]
    approach = getattr(mission,'approach',None)
    if approach:
        observer.target_vel = torch.zeros_like(observer.target)
        observer.incoming_velocity = tensor(np.stack([tracker.predict(plan['mid']+3.)[0][1]
                                                      for (_,tracker),plan in zip(approach.channels,plans)]))
    crossing = tensor([plan['mid']+3. for plan in plans])
    braking = tensor(np.stack([empty_brake(np.arange(horizon+1)*DT-3.-plan['mid']) for plan in plans],1))
    brake_tick = ((crossing+.86)/DT).round().long()
    if mission:
        withheld = tensor([plan['turns'].get('rejected',False) for plan in plans]).bool()
        brake_tick.masked_fill_(withheld,horizon+1)
    missed = torch.zeros_like(env.released)
    entry = tensor([plan['entry'] for plan in plans])
    deceleration = stack('braking')
    empty = stack('empty') if mission else None
    heave = stack('heave') if args.heave_gain or args.control.get('heave_gain') else None
    hold = tensor([plan['preview_hold'] for plan in plans])
    feed = stack('feed') if args.response_model and args.route!='line' else None
    response_gain = tensor([plan['response_gain'] for plan in plans])
    slots = torch.arange(len(cases),device=env.device)
    joint = tensor([plan.get('joint',False) for plan in plans]).bool()
    if approach and not prefix:
        for slot,plan in enumerate(plans):
            stop = plan['release_tick']+1
            command[:stop,slot] = 0.
            path[:stop,slot] = path[0,slot].clone()
            force[:stop,slot] = 0.
            force[:stop,slot,:,2] = 1.4715
    shift = torch.zeros_like(observer.target)
    if args.video:
        from research.transport.record import TransportCamera
        scoring = LiveScore(argparse.Namespace(ms=args.ms,speed=cases[0]['speed']))
        route = path[:horizon+1:8,0,0]+env.envs_positions[0]
        if camera:
            camera.route = route
            scoring.tick = prefix*env.substeps
        else:
            camera = TransportCamera(env,args,folder,route)
    learning = None
    if args.compare:
        from .train import Rollout
        policies = []
        for name,checkpoint in zip(('R1','R2'),args.compare):
            params = argparse.Namespace(**dict(vars(args),checkpoint=checkpoint,method=name))
            policies.append(Rollout(params,cases,plans,env.device))
        def combined(*inputs):
            narrow,wide = [policy.act(*inputs) for policy in policies]
            return torch.cat((torch.zeros_like(narrow[:args.count//3]),narrow.chunk(3)[1],wide.chunk(3)[2]))
        observer.policy = combined
    if args.checkpoint or args.train:
        from .train import Rollout
        learning = Rollout(args,cases,plans,env.device)
        observer.policy = learning.act
    observations = []
    synchronization = []
    probe = getattr(args,'probe_seconds',None)
    if probe:
        env.segment_samples = []
        horizon = round(probe/DT)
    for tick in range(prefix+1,horizon+1):
        if getattr(mission,'suffix',None) is not None:
            mission.install_suffix(tick,plans,path,command,force,camera)
        if mission and mission.updates:
            mission.updates.step(tick,observer,command,path,force)
        if mission and getattr(mission,'dispatcher',None):
            mission.dispatcher.step(tick,env,observer,path,command,None,force,camera)
        if tick==376:
            env.conditioning = False
            observer.target.copy_(targets[0 if mission else 375])
        phase = tick*DT-crossing
        if approach:
            approach.step(tick,observer,plans,command,path,empty,force)
        elif tick>375:
            active = ((-phase-.20)/.45).clamp(0.,1.)
            observer.target.lerp_(targets[tick],.055*active[:,None])
            observer.target_age = ages[tick]
            shift = (observer.target-targets[0 if mission else 375])*((1.-phase)/.8).clamp(0.,1.)[:,None]
        observer.preview = path[[tick,tick+10,tick+20,tick+40]].transpose(0,1)
        target = command[tick]
        planned,axis = force[tick],normal[tick]
        if tick>375 and observer.compliance in ('phase','predictive'):
            advance = observer.synchronize(phase)
            offset = advance/DT
            lower = offset.floor().long()
            delayed = command[tick+lower,slots,:,:,2].lerp(command[tick+lower+1,slots,:,:,2],
                                                          (offset-lower)[:,None,None])
            target = target.clone()
            target[...,2] = delayed
            synchronization.append(torch.stack((phase,observer.onset,advance,observer.protection),1))
        if tick>375 and args.route!='line':
            advance = ((.043+.18*(observer.estimate-.2))/DT).round().long().clamp(3,8)
            blend = ((tick-entry)/100.).clamp(0.,1.)
            blend = blend*observer.gate.lerp(observer.handover,hold)
            blend = blend.masked_fill(joint,0.)
            target = target.lerp(command[tick+advance,slots],blend[:,None,None,None])
            planned = planned.lerp(force[tick+advance,slots],blend[:,None,None])
            axis = axis.lerp(normal[tick+advance,slots],blend[:,None])
            if heave is not None:
                loading = ((observer.estimate-.21)/.08).clamp(0.,1.)*observer.handover
                target[:,:,:,2] += heave[tick,:,:,None]*loading[:,None,None]
            if feed is not None:
                scale = ((observer.estimate-.2)/.1).clamp(-1.,1.)
                prediction = feed[tick,:,0]+scale[:,None]*feed[tick,:,1]
                correction = prediction*(response_gain*observer.handover)[:,None]
                correction *= 1.2/correction.norm(dim=1,keepdim=True).clamp_min(1.2)
                target[:,2,:,:2] += correction[:,None]
            if args.lag:
                behind = tick-args.lag
                weight = deceleration[tick]*((tick-entry)/100.).clamp(0.,1.)
                def delayed(values):
                    factor = blend.view((-1,)+(1,)*(values.ndim-2))
                    return values[behind].lerp(values[behind+advance,slots],factor)
                target = target.lerp(delayed(command),weight[:,None,None,None])
                planned = planned.lerp(delayed(force),weight[:,None,None])
                axis = axis.lerp(delayed(normal),weight[:,None])
        missed |= (tick==brake_tick) & (observer.age_ticks==0) & (observer.speed>=4.5)
        if mission:
            target = torch.where(missed[:,None,None,None],empty[tick],target)
        env.command_position.copy_(initial+target[:,0]+shift[:,None])
        env.command_position[:,:,2] -= offsets*min(1.,tick/300.)
        env.command_velocity.copy_(target[:,1])
        env.feedforward.copy_(target[:,2])
        change = braking[tick,:,:,None]*axes[:,0,None]*missed[:,None,None]
        env.command_position += change[:,0,None]
        env.command_velocity += change[:,1,None]
        env.feedforward += change[:,2,None]
        env.transport_reference.copy_(path[tick])
        env.reference = env.transport_reference[:,0]
        env.planned_force,env.planned_normal = planned,axis
        try:
            state = env._step(state)
        except BaseException:
            if camera:
                camera.writer.close()
            raise
        failures = record_step()
        if approach and tick<=max(plan['entry'] for plan in plans):
            approach.sample(tick,[sample[:,12:15] for sample in env.contact_samples])
        if tick>375 and (approach or getattr(args,'backend',None)=='joint'):
            markers = observer.packets[-1][0]
            if observer.reduced is not None:
                markers = torch.cat((markers,torch.full_like(markers[:,:4],float('nan'))),1)
            observations.append(torch.cat((markers,observer.imu_velocity,
                observer.center[:,None],observer.velocity[:,None],observer.target[:,None],
                observer.reaction,observer.lost[:,None,None].expand(-1,1,3),observer.corners,
                observer.corner_velocity,axis[:,None],observer.filtered_rate),1))
        if camera:
            physical = torch.stack(env.contact_samples)[:,0].cpu().numpy()
            if approach:
                camera.aim = tensor(plans[0]['aim'])+env.envs_positions[0]
                for sample in physical:
                    if sample[5]:
                        camera.contact_speed = np.linalg.norm(sample[6:9]),np.linalg.norm(sample[6:9]-sample[15:18])
            current = projected(physical,plans[0]['frame'])
            lost = camera.score is None and scoring.lost(current)
            camera.frame(tick,lost or bool(failures[0].any()) or bool(mission and withheld[0]))
        if tick%250==0 or tick==horizon:
            print('FLIGHT',tick,'released',int(env.released.sum()),'failed',int(failures.any(1).sum()),
                  'tip',round(float(env.peaks[:,:4].max()),4),flush=True)
        if env.hard_stop.all():
            break
    data,raw,est = map(host_trace,(history,samples,estimates))
    if observations:
        np.savez_compressed(folder/'measurements.npz',from_tick=376,packets=host_trace(observations),
                            net_mass=float(observer.net_mass),sensor_mode=getattr(args,'sensor_mode','16pt'))
    if synchronization:
        np.savez_compressed(folder/'phase.npz',from_tick=376,nominal_onset_shift_protection=host_trace(synchronization))
    if probe:
        np.savez_compressed(folder/'probe.npz',data=data,samples=raw,observer=est,
                            loads=host_trace(forces) if forces else [],edges=env.net_edges.cpu().numpy(),
                            segments=host_trace(env.segment_samples))
        print('UNSCORED PROBE',folder,flush=True)
        return
    history.clear()
    samples.clear()
    estimates.clear()
    if not args.train:
        np.savez_compressed(folder/'trace.npz',data=data,samples=raw,observer=est)
        if forces:
            np.savez_compressed(folder/'loads.npz',connection_chord_rate_limit=host_trace(forces))
        scoring_data = {}
        for slot,plan in enumerate(plans):
            scoring_data.update({f'{slot}-{key}':plan[key] for key in ('reference','frame','mid','horizon')})
            scoring_data.update({f'{slot}-{key}':value for key,value in (plan['turns'] or {}).items()})
        np.savez_compressed(folder/'scoring.npz',**scoring_data)
    rows = [evaluate_case(slot,case,plans[slot],data,raw,est,args.ms) for slot,case in enumerate(cases)]
    if mission:
        mission.finish(rows,plans,data,raw,missed,folder)
    if args.compare:
        for slot,row in enumerate(rows):
            row['method'] = ('M3','R1','R2')[slot//(args.count//3)]
    for key,values in adjustments(args).items():
        if values:
            for slot,row in enumerate(rows):
                row[key] = values[slot//(args.count//len(values))]
    save_csv(folder/'episodes.csv',rows)
    if camera:
        camera.finish(rows[0])
    if args.train and not args.probe:
        stopped = [slot for slot,row in enumerate(rows) if row['hard_stop_s'] is not None]
        if stopped:
            for slot in stopped:
                end = round(rows[slot]['hard_stop_s']*1000/args.ms)+1
                begin = max(0,end-1000//args.ms)
                window = slice(begin//env.substeps,(end+env.substeps-1)//env.substeps)
                np.savez_compressed(folder/f'stop-{slot}.npz',begin=begin,samples=raw[begin:end,slot],
                                    data=data[window,slot],observer=est[window,slot])
            raise RuntimeError('Depth hard stop: inspect flight before updating policy')
        with torch.enable_grad():
            learning.finish(data,raw,rows,folder)
    print('COMPLETE',folder,[sum(row[key] for row in rows) for key in ('captured','arrived','actual','passed')],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--base',type=int,required=True)
    parser.add_argument('--count',type=int,default=18)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--method',choices=('M1','M2','M3','R1','R2'),default='M3')
    parser.add_argument('--control',type=Path,help='One fixed development-selected controller JSON for all routes')
    parser.add_argument('--domain',choices=DOMAINS,default='wide')
    parser.add_argument('--route',choices=ROUTES,default='line')
    parser.add_argument('--ms',type=int,choices=(1,2),default=2)
    parser.add_argument('--lag',type=int,choices=range(13),default=0)
    parser.add_argument('--clearance',type=float,nargs='+',help='Development-only vertical intercept offsets, mm')
    parser.add_argument('--bend-gain',type=float,nargs='+',help='Development-only common feedforward gains')
    parser.add_argument('--heave-gain',type=float,nargs='+',help='Estimated-load heave preview gain')
    parser.add_argument('--inward-mm',type=float,nargs='+',help='Desired inboard offset at 7 m/s² in the response solver')
    parser.add_argument('--preview-hold',type=float,nargs='+',help='Retain preview timing independently of feedback authority')
    parser.add_argument('--axial-gain',type=float,nargs='+',help='Predicted extension relief in the estimated stretch direction')
    parser.add_argument('--response-model',type=Path,help='Development data fit from stage8.response')
    parser.add_argument('--response-gain',type=float,nargs='+')
    parser.add_argument('--yield-mm',type=float,nargs='+',help='Development-only common longitudinal yield, mm')
    parser.add_argument('--pitch-mm',type=float,nargs='+',help='Fore/aft differential height adjustment per side, mm')
    parser.add_argument('--fast-pitch-mm',type=float,nargs='+',help='Extra tilt at the upper end of the speed range')
    parser.add_argument('--release-lead-ms',type=float,nargs='+',help='Advance the return of extra tilt to level')
    parser.add_argument('--lift-lead-ms',type=float,nargs='+',help='Advance lift for short approach times')
    parser.add_argument('--bow-mm',type=float,nargs='+',help='Post-intercept front pair vertical pulse, mm')
    parser.add_argument('--settle-gain',type=float,nargs='+',help='Horizontal net velocity damping near terminal hover')
    parser.add_argument('--drop-limit',type=float,nargs='+',help='Early speed loss triggering front unloading, m/s; zero disables')
    parser.add_argument('--probe',action='store_true',help='Replay training scenarios and exploration without a policy update')
    parser.add_argument('--video',action='store_true')
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--seed',type=int,default=13201)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--compare',nargs=2,metavar=('NARROW','WIDE'))
    args = parser.parse_args()
    if args.probe and (not args.train or not args.checkpoint):
        parser.error('A training probe requires --train and --checkpoint')
    if args.probe:
        args.probe_count = args.count
    learned = args.method in ('R1','R2')
    if learned != bool(args.train or args.checkpoint) or (args.train and (args.ms!=2 or args.video or args.route=='s-curve')):
        parser.error('Invalid learning configuration')
    if args.count<1 or (args.video and args.count!=1) or (args.domain in ('low','empty') and args.route!='line'):
        parser.error('Invalid batch')
    if args.compare and (args.train or args.method!='M3' or args.video or args.route=='s-curve'):
        parser.error('Comparison requires M3, two policies and a development route')
    sweeps = [values for values in adjustments(args).values() if values]
    args.control = read(args.control) if args.control else {}
    if bool(args.response_model)!=bool(args.response_gain) or (args.response_model and args.route=='line'):
        parser.error('Response model and gain are paired transport development options')
    args.response_model = read(args.response_model) if args.response_model else fixed_response(args.control)
    if args.control and (sweeps or args.lag or set(args.control)-set(adjustments(args))-{'response_weights'}
                         or not all(np.isfinite(float(value)) for key,value in args.control.items() if key!='response_weights')):
        parser.error('Use a single fixed controller or a development sweep')
    if args.release_lead_ms and not args.fast_pitch_mm:
        parser.error('Release lead requires fast pitch')
    if (args.inward_mm and not args.bend_gain) or (args.control.get('inward_mm') and not args.control.get('bend_gain')):
        parser.error('Inboard correction requires bend feedforward')
    if sweeps and ((args.train and not args.probe) or args.compare or args.video or args.route=='s-curve'):
        parser.error('Offset sweep is for single-method development only')
    if not all(0.<=value<=1. for value in args.preview_hold or [args.control.get('preview_hold',0.)]):
        parser.error('Preview hold must lie in [0,1]')
    if ((args.bend_gain or args.heave_gain or args.preview_hold) and args.route=='line') or sum(len(values)>1 for values in sweeps)>1:
        parser.error('Change one factor at a time on a transport route')
    args.output.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(args.output).free<30*1024**3:
        raise RuntimeError('Less than 30 GB free')
    args.mode,args.net,args.attachment_profile,args.preload = 'loaded','msd','D',False
    args.contact_model,args.shared_nodes,args.variant = 'smooth',False,args.method
    args.level,args.planner = 2,'continuous-minco'
    args.phase_mode = 'braking' if args.lag else 'nominal'
    cases = []
    for slot in range(args.count):
        index = args.index+slot
        domain = args.domain
        if args.train:
            if args.method=='R1' or index%20 in (17,18):
                domain = 'original'
            if index%20==19:
                domain = 'low' if args.route=='line' else 'nominal'
        cases.append(draw(args.base+slot,index,domain,args.train))
    plans = []
    for number in range(max(map(len,sweeps),default=1)):
        settings = {key:values[number if len(values)>1 else 0] if values else 0.
                    for key,values in adjustments(args).items()}
        settings.update(args.control)
        block = [plan_case(case,args.route,args.train,clearance=settings['clearance_mm']*.001,
                    bend_gain=settings['bend_gain'],yield_distance=settings['yield_mm']*.001,
                    pitch_delta=settings['pitch_mm']*.001,fast_pitch=settings['fast_pitch_mm']*.001,
                    release_lead=settings['release_lead_ms']*.001,heave_gain=settings['heave_gain'],
                    lift_lead=settings['lift_lead_ms']*.001,inward=settings['inward_mm']*.001,
                    model=args.response_model['weights'] if args.response_model else None,
                    bow=settings['bow_mm']*.001) for case in cases]
        for plan in block:
            plan['preview_hold'] = settings['preview_hold']
            plan['axial_gain'] = settings['axial_gain']
            plan['response_gain'] = settings['response_gain']
            plan['settle_gain'] = settings['settle_gain']
            plan['drop_limit'] = settings['drop_limit']
        plans.extend(block)
    if sweeps:
        cases = cases*(len(plans)//len(cases))
        args.count = len(cases)
    if args.compare:
        cases,plans,args.count,args.method = cases*3,plans*3,args.count*3,'paired'
    folder = args.output/('video' if args.video else 'episodes')/(args.method+'-'+args.route+datetime.now().strftime('-%H%M%S-%f'))
    folder.mkdir(parents=True)
    write(folder/'config.json',dict(vars(args),output=str(args.output),checkpoint=str(args.checkpoint or '')))
    write(folder/'scenes.json',cases)
    cfg = evaluation_config(args.count,args.video,'NetTransport',['task.mode=loaded',f'task.sim.dt={args.ms/1000}'])
    cfg.task.net,cfg.task.attachment_profile = 'msd','D'
    with open_dict(cfg.task):
        cfg.task.pickup,cfg.task.observer,cfg.task.payload_scenarios = True,'S4',cases
    cfg.task.env.max_episode_length = max(plan['horizon'] for plan in plans)
    if args.video:
        cfg.viewer.resolution = [1920,1080]
        cfg.task.sim.enable_scene_query_support = False
        cfg.task.origin = cases[0]['start']
    app = init_simulation_app(cfg)
    try:
        fly(cfg,args,cases,plans,folder)
    except BaseException as error:
        traceback.print_exc()
        write(folder/'abort.json',dict(reason=str(error),allocated=args.count,video_incomplete=args.video))
        raise
    finally:
        app.close()


if __name__=='__main__':
    main()
