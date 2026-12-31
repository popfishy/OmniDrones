"""Independent PhysX sizing flights. No pickup scores are produced here."""

import argparse
from pathlib import Path
import shutil
import traceback
from time import perf_counter

import numpy as np
import torch
from omegaconf import open_dict
from scipy.ndimage import gaussian_filter1d

from omni_drones import init_simulation_app
from omni_drones.controllers.net_transport import TransportControl
from omni_drones.planning.net_dynamics import equilibrium,REST,CORNERS
from omni_drones.planning.net_attachment import PROFILES
from research.capture.stage7.reference import DT, smooth, derivatives
from research.common.runtime import evaluation_config, read, save_csv, write
from research.transport.payload_cases import draw_payload
from research.transport.seating import cushion_height


def reference(width,rate,speed,mode,preview=False):
    duration = 1.875*(1.25-width)/rate
    duration = max(duration,.5)
    start = 5.4+duration
    stop = start+6.
    time = np.arange(0.,stop+duration+5.,DT)
    pulse = smooth((time-5.)/duration)*smooth((stop+.4+duration-time)/duration)
    size = 1.25+(width-1.25)*pulse
    relative = np.broadcast_to(REST[CORNERS],(len(time),4,3)).copy()
    relative[:,:,1] *= size[:,None]/1.25
    if mode=='both':
        relative[:,:,0] *= size[:,None]/1.25
    phase = (time-start)/6.
    velocity = speed*smooth(phase*3)*smooth((1.-phase)*3)
    heading = smooth(phase)*np.pi/2 if mode=='turn' else np.zeros_like(time)
    distance = np.cumsum(velocity[:,None]*np.stack([np.cos(heading),np.sin(heading)],-1),axis=0)*DT
    if mode=='turn':
        rotation = np.stack([np.cos(heading),np.sin(heading),-np.sin(heading),np.cos(heading)],-1).reshape(-1,2,2)
        relative[:,:,:2] = relative[:,:,:2]@rotation
    center = derivatives(np.column_stack((distance,np.zeros(len(time)))))
    delta = derivatives(relative-REST[CORNERS])
    command = delta+center[:,:,None]
    command[:,0,:,:2] += .12*center[:,2,None,:2]
    if preview:
        command = derivatives(command[:,0])
        command[:,2,:,:2] += .18*gaussian_filter1d(np.gradient(command[:,2,:,:2],DT,axis=0),6,axis=0)
    command[:,2,:,:2] += .8*center[:,2,None,:2]-.2*command[:,1,:,:2]
    return center,command,(time>=start)&(time<=stop),heading


@torch.no_grad()
def fly(cfg,folder,cases,refs,loaded,forests=None,video=False,online=None):
    from omni_drones.envs.transport.net_transport import NetTransport
    from .clearance import plant,SweptBounds
    class ForestTransport(NetTransport):
        def _post_clone(self):
            super()._post_clone()
            plant(self,forests)

        def _check_motion(self,*args):
            super()._check_motion(*args)
            if hasattr(self,'minimum_spacing'):
                self.minimum_spacing = torch.minimum(self.minimum_spacing,self.spacing)
    env = ForestTransport(cfg) if forests else NetTransport(cfg)
    env.eval()
    env.contact_model = 'smooth'
    env.set_seed(95101)
    tensor = env.start.new_tensor
    autonomous = 'baseline' in cases[0]
    if autonomous:
        from research.capture.stage8.run import setup
        from research.capture.stage8.scenarios import frame
        heights = setup(env,cases,tensor(np.stack([frame(case['yaw']) for case in cases])))
    else:
        shape = equilibrium(REST[CORNERS],80.,connector=PROFILES['D'])
        env.node_template[0].add_(tensor(shape-REST))
    env.start[:,2] = 3.64 if loaded else 3.2
    controller = TransportControl(env,'sharing',.65,1.)
    controller.allocator.limit_unload_rate = True
    controller.terminal_feedback = float(cases[0].get('terminal_gain',0.))
    if video:
        env.sim.render()
    state = env.reset()
    if forests:
        env.minimum_spacing = env.spacing.clone()
    camera = None
    if video:
        from research.transport.record import TransportCamera
        args = argparse.Namespace(route='forest-preloaded',planner=cases[0]['method'],method='sharing',ms=round(env.dt*1000),
                                  net='msd',preload=True,mode='loaded',level=8,attachment_profile='D',
                                  contact_model='smooth',variant='MINCO',shared_nodes=False,count=1)
        route = tensor(refs[0][0][::8,0])+env.envs_positions[0]+tensor([0.,0.,3.2])
        route[:,:2] += env.start[0,:2]
        args.overview = cases[0].get('overview',False)
        args.follow_3d = cases[0].get('follow_3d',False)
        if 'policy' in cases[0]:
            args.level,args.planner = 10,cases[0]['policy']
        camera = TransportCamera(env,args,folder,route)
    initial = env.command_position.clone()
    last = controller.corner_force.clone()
    peak = torch.zeros(len(cases),device=last.device)
    peak_tick = torch.zeros_like(peak)
    def advance(state):
        try:
            state = env._step(state)
        except BaseException:
            if camera:
                camera.writer.close()
            raise
        slew = (controller.corner_force-last).abs().amax(1)/DT
        peak_tick.copy_(torch.where(slew>peak,env.progress_buf.float(),peak_tick))
        peak.copy_(torch.maximum(peak,slew))
        last.copy_(controller.corner_force)
        return state
    if loaded:
        for tick in range(375):
            if autonomous:
                env.command_position[:,:,2] = initial[:,:,2]-heights*float(smooth(tick/300.))
            state = advance(state)
            if camera and tick<374:
                camera.frame(tick+1-375,bool(env.fail[0].any() or controller.unsafe_attitude[0]))
        if forests:
            prep_spacing = env.minimum_spacing.clone()
        state = env.seat_payload()
        if camera:
            camera.frame(0,bool(env.fail[0].any() or controller.unsafe_attitude[0]))
        env.start[:,2] -= .44
        if autonomous:
            initial[:,:,2] -= heights
        if forests:
            bounds = [20.,29.] if 'terrain' in cases[0] else [20.,10.]
            env.clearance_monitor = SweptBounds(env,forests,bounds if autonomous else None)
            env.clearance_monitor.horizons = tensor([(len(ref[0])-1)*env.substeps for ref in refs])
    total = max(len(item[0]) for item in refs)
    clock = np.arange(total)*DT
    rise = (.09 if loaded else .44)*smooth(clock/3.2)
    if loaded:
        rise -= .016*np.sin(np.pi*np.clip((clock-.16)/.85,0.,1.))**4
    def stack(index):
        return tensor(np.stack([item[index][np.arange(total).clip(max=len(item[0])-1)] for item in refs],axis=1))
    path,drive,heading = stack(0),stack(1),stack(3)
    prior = stack(4) if len(refs[0])>4 else None
    if autonomous:
        feedback = tensor([case.get('feedback',0.) for case in cases])
        drive[:,:,2,:,:2] *= tensor([case.get('feed_scale',1.) for case in cases])[None,:,None,None]
    drive[...,2] += tensor(derivatives(rise))[:,None,:,None]
    if loaded:
        scale = tensor([case['cushion'] for case in cases])
        drive[...,2] += tensor(derivatives(cushion_height(clock)))[:,None,:,None]*scale[None,:,None,None]
    history = []
    started = perf_counter()
    tick = 0
    while tick+1<total:
        tick += 1
        if online:
            online.step(tick,env,controller.observer,path,drive,heading,prior,camera)
            if online.panel and online.panel.exit:
                write(folder/'interactive.json',dict(elapsed=tick*DT,failures=env.fail.tolist(),goal=cases[0]['goal']))
                return
            if online.panel and tick+7500>=total:
                online.extend(env,controller.observer)
                def pad(values):
                    return torch.cat((values,values[-1:].expand(7500,*values.shape[1:])))
                path,drive,heading,prior = map(pad,(path,drive,heading,prior))
                total += 7500
        env.command_position.copy_(initial+drive[tick,:,0])
        env.command_velocity.copy_(drive[tick,:,1])
        env.feedforward.copy_(drive[tick,:,2])
        env.transport_reference.copy_(path[tick])
        env.transport_reference[:,0] += env.start
        env.reference = env.transport_reference[:,0]
        if prior is not None:
            env.planned_force = prior[tick]
            env.planned_normal = torch.nn.functional.normalize(path[tick,:,2]+tensor([0.,0.,9.81]),dim=-1)
            if tick>625:
                estimate = controller.observer
                error = env.reference[:,:2]-estimate.center[:,:2]
                rate = path[tick,:,1,:2]-estimate.velocity[:,:2]
                correction = (2.4*error+1.6*rate).clamp(-1.2,1.2)
                env.feedforward[:,:,:2] += feedback[:,None,None]*correction[:,None]
        state = advance(state)
        normal = torch.stack((-heading[tick].sin(),heading[tick].cos()),1)
        nodes,_,ropes,_ = env._link_poses()
        def span(points,radius):
            return ((points[...,:2]-env.reference[:,None,:2])*normal[:,None]).sum(-1).abs().amax(1)+radius
        width = span(env.drone.pos,.26)
        extent = torch.maximum(width,torch.maximum(span(nodes,.012),span(ropes.flatten(1,2),.08)))
        if loaded:
            extent = torch.maximum(extent,span(env.payload[:,None],0.)+env.half_payload[:,0].norm(dim=1))
        separation = ((env.drone.pos[:,[0,1],:2]-env.drone.pos[:,[2,3],:2])*normal[:,None]).sum(-1).abs().mean(1)
        values = [width*2,extent*2,env.spacing,env.peaks[:,:4].amax(1),env.depth,
                  (env.net_center-env.reference).norm(dim=1),env.net_velocity.norm(dim=1),
                  controller.corner_force.amax(1),controller.unsafe_attitude,peak,separation,env.support]
        if autonomous:
            samples = torch.stack(env.contact_samples)
            supported = ((samples[:,:,0]>=.10)&samples[:,:,1].bool()).all(0)
            offset = env.payload-env.reference+tensor([0.,0.,.187])
            values.extend([env.normal[:,2],(env.velocity-env.net_velocity).norm(dim=1),
                           offset.norm(dim=1),supported,env.payload_escape.any(1),*env.net_velocity.unbind(1),
                           *env.net_center.unbind(1),*env.payload.unbind(1),peak_tick.clone()])
        if not online or not online.panel:
            history.append(torch.cat([torch.stack(values,1),env.fail],1))
        if camera:
            outside = refs[0][2][tick] and values[5][0]>.45
            camera.frame(tick,bool(env.fail[0].any() or controller.unsafe_attitude[0] or peak[0]>18.001 or outside))
        if tick%500==0:
            print('CALIBRATE',tick,total,env.fail.sum(0).tolist(),flush=True)
    history = torch.stack(history).cpu().numpy()
    rows = []
    for slot,(case,ref) in enumerate(zip(cases,refs)):
        data = history[:len(ref[0])-1,slot]
        moving = data[ref[2][1:]]
        failures = [key for key,value in zip(env.failure_names,data[:,-len(env.failure_names):].max(0)) if value]
        if data[:,8].max():
            failures.append('attitude')
        if data[:,9].max()>18.001:
            failures.append('slew')
        if data[-64:,5:7].max()>.30:
            failures.append('recovery')
        if moving[:,5].max()>.45:
            failures.append('tracking')
        rows.append(dict(slot=slot,**case,passed=int(not failures),reason='|'.join(failures),
            seating_mm=float(data[:500,3].max()*1000),transport_mm=float(data[500:,3].max()*1000),
            measured_width=float(moving[:,10].mean()),recovered_width=float(data[-64:,10].mean()),
            width_rate=float(abs(np.diff(data[500:,10])).max()/DT),unsupported_ticks=int((data[500:,11]==0).sum()) if loaded else 0,
            projected_m=float(moving[:,1].max()),carrier_m=float(moving[:,0].max()),min_spacing=float(data[:,2].min()),
            tip_mm=float(data[:,3].max()*1000),depth_mm=float(data[:,4].max()*1000),
            track_m=float(moving[:,5].max()),peak_speed=float(moving[:,6].max()),
            force_n=float(data[:,7].max()),slew=float(data[:,9].max())))
        if forests:
            monitor = env.clearance_monitor
            rows[-1].update(prep_min_spacing=float(prep_spacing[slot]),substep_min_spacing=float(env.minimum_spacing[slot]))
            rows[-1].update(gap=float(monitor.closest[slot]),gate_span=float(monitor.envelope[slot]),
                            first_unsafe=float(monitor.first[slot]),end_loaded=int(data[-64:,11].all() and data[-64:,5:7].max()<=.30))
        if autonomous:
            rows[-1]['broad_steps'] = int(monitor.broad[slot])
            rows[-1].update(transport_score(case,ref,data,failures))
            if case['method']=='joint':
                rows[-1].update(arrival(data,case,failures))
                rows[-1]['wall_s'] = perf_counter()-started
                if online:
                    online.score(slot,rows[-1],data)
    if online:
        np.savez_compressed(folder/'trajectory.npz',center=history[:,:,20:23],payload=history[:,:,23:26],
                            speed=history[:,:,6],support=history[:,:,15],reference=path[1:,:,0].cpu().numpy(),
                            heading=heading[1:].cpu().numpy(),spans=np.stack([ref[5][1:] for ref in refs]))
    elif autonomous and not video:
        np.savez_compressed(folder/'motion.npz',net=history[:,:,20:23],velocity=history[:,:,17:20],
                            reference=path[1:,:,:,:2].cpu().numpy(),lengths=[len(ref[0])-1 for ref in refs])
    if camera:
        rows[0]['first_failure'] = (camera.score or camera.horizon)-camera.prep if rows[0]['reason'] else 0
        camera.finish(rows[0])
    save_csv(folder/'episodes.csv',rows)
    print('COMPLETE',folder,sum(row['passed'] for row in rows),len(rows),flush=True)


def arrival(data,case,failures):
    section = data[-314:]
    payload = np.linalg.norm(section[:,23:26]+[0.,0.,.187]-case['goal'],axis=1)
    center = np.linalg.norm(section[:,20:23]-case['goal'],axis=1)
    reached = len(section)==314 and section[:,15].all() and payload[:64].max()<=.30
    stable = reached and max(payload[64:].max(),center[64:].max())<=.45
    unsafe = set(failures)-{'recovery','terminal'}
    return dict(arrival=int(reached),stable=int(stable),functional=int(stable and not unsafe),
                hold_error=float(max(payload.max(),center.max())))


def transport_score(case,ref,data,failures):
    from research.transport.mission import progress
    begin = np.flatnonzero(ref[2])[0]
    tail = data[-64:]
    delivered = bool(tail[:,15].all() and tail[:,14].max()<=.30)
    if not delivered or tail[:,12].min()<np.cos(np.pi/15) or tail[:,13].max()>.35:
        failures.append('terminal')
    if data[:,7].max()>2.50001:
        failures.append('allocation')
    if data[:,16].any():
        failures.append('escape')
    section = ref[0][begin:,0]+case['start']
    arc = np.r_[0.,np.linalg.norm(np.diff(section,axis=0),axis=1).cumsum()]
    goals = section[np.searchsorted(arc,np.r_[np.arange(.2,arc[-1],.2),arc[-1]])]
    trace = data[begin-1:,20:26]
    passed = progress(np.column_stack((trace[:,:3],trace[:,:3],trace[:,3:])),goals,True)
    if passed!=len(goals):
        failures.append('corridor')
    supported = data[begin-1:,15].astype(bool)
    speed = data[begin-1:,17:20]
    tangent = ref[0][begin:,1]
    forward = (speed*tangent).sum(1)/np.maximum(.01,np.linalg.norm(tangent,axis=1))
    elapsed = (len(data)-begin)*DT
    effective = min(case['baseline'],case['length'])/elapsed
    continuous = np.convolve((forward>=3.).astype(int),np.ones(125),mode='valid').max()>=125
    segment = forward[max(0,case['open_start']-begin):max(0,case['open_stop']-begin)]
    open_fast = len(segment)>=125 and np.convolve((segment>=3.).astype(int),np.ones(125),mode='valid').max()>=125
    curvature = np.linalg.norm(np.cross(tangent,ref[0][begin:,2]),axis=1)/np.maximum(.01,np.linalg.norm(tangent,axis=1)**3)
    bends = (curvature>.16)&(np.linalg.norm(tangent,axis=1)>.5)
    lost = np.flatnonzero(~data[500:,15].astype(bool))
    first = (int(lost[0])+501)*DT if len(lost) else None
    start = begin*DT
    return dict(passed=int(not failures),reason='|'.join(failures),delivered=int(delivered),
                slew_peak_s=float(data[-1,26]*DT),first_loss_s=first,depart_s=start,first_loss_phase=('none' if first is None else
                    'settling' if first<5. else 'formation' if first<start else 'travel' if first<start+case['duration'] else 'recovery'),
                strict=int(not failures and supported.all()),lost_ticks=int((~supported).sum()),
                elapsed=elapsed,baseline_speed=case['baseline']/elapsed,effective=effective,
                arc_speed=float(np.linalg.norm(np.diff(trace[:,:3],axis=0),axis=1).sum()/elapsed),
                sustained3=int(continuous),open_fast=int(open_fast),open_eligible=int(case['open_length']>=4.),
                fraction2=float((forward>=2.).mean()),fraction3=float((forward>=3.).mean()),
                speed_pass=int(not failures and effective>=[2.3,2.,1.5][case['level']-1]),
                bend_seconds=float(bends.sum()*DT),bend_speed=float(forward[bends].mean()) if bends.any() else None,
                bend_error=float(data[begin-1:,5][bends].max()) if bends.any() else None,
                checkpoints=passed,required=len(goals),terminal_payload=float(tail[:,14].max()),
                terminal_error=float(tail[:,5].max()),terminal_speed=float(tail[:,6].max()),
                terminal_relative=float(tail[:,13].max()),terminal_tilt_deg=float(np.rad2deg(np.arccos(tail[:,12].min().clip(-1.,1.)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--empty',action='store_true')
    parser.add_argument('--speed',type=float,default=1.)
    parser.add_argument('--rates',type=float,nargs='+',default=[.1,.2,.3])
    parser.add_argument('--cushion',type=float,nargs='+',default=[1.])
    parser.add_argument('--maps',type=Path)
    parser.add_argument('--forest',type=Path)
    parser.add_argument('--replay-failures',type=Path)
    parser.add_argument('--low-review',type=Path)
    parser.add_argument('--compare-feedback',action='store_true')
    parser.add_argument('--feedback',type=float,default=0.)
    parser.add_argument('--feed-scale',type=float,default=1.)
    parser.add_argument('--shaping',type=float,default=0.)
    parser.add_argument('--preview-model',type=Path)
    parser.add_argument('--rapid',action='store_true')
    parser.add_argument('--sprint',choices=('all','sparse'))
    parser.add_argument('--brake-preview',action='store_true')
    parser.add_argument('--terminal-gain',type=float,default=0.)
    parser.add_argument('--formation',type=float,nargs=3,metavar=('HOLD','RATE','SIGMA'))
    parser.add_argument('--pace',type=float,nargs=3,metavar=('LONG','LAT','BASE'))
    parser.add_argument('--level',type=int,choices=(1,2,3),nargs='+',default=[1,2,3])
    parser.add_argument('--count',type=int,default=1)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--ms',type=int,choices=(1,2),default=2)
    parser.add_argument('--fixed',action='store_true')
    parser.add_argument('--overview',action='store_true')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--video-slot',type=int)
    parser.add_argument('--mode',choices=['single','both','turn'],default='single')
    args = parser.parse_args()
    if args.sprint and (not args.rapid or not args.brake_preview or args.speed!=3.5):
        parser.error('Short acceleration profile requires --rapid --brake-preview --speed 3.5')
    if args.brake_preview and (not args.forest or args.speed<=1. or not args.preview_model):
        parser.error('Brake preview requires variable speed forest transport and a preview model')
    if args.terminal_gain < 0. or args.terminal_gain > 1.5:
        parser.error('Terminal gain must be between 0 and 1.5')
    if args.formation is not None and (args.formation[0]<0. or args.formation[0]>.55 or
                                       not 0.<args.formation[1]<=.20 or not 0.<args.formation[2]<=.28):
        parser.error('Formation parameters exceed the validated range')
    if args.pace is not None and (not 1.5<=args.pace[0]<=2.35 or not 1.5<=args.pace[1]<=2.35 or
                                  not 2.85<=args.pace[2]<=3.5):
        parser.error('Pace must stay within the tested acceleration and cruise range')
    if args.rapid and (not args.forest or args.speed<3. or not args.shaping or not args.preview_model):
        parser.error('Rapid timing requires a shaped forest reference at 3 m/s or higher and a preview model')
    if args.forest and args.speed>1.:
        from .transport import gate
        if args.low_review is None or not gate(args.low_review):
            parser.error('Forest acceleration requires a successful low speed review')
    if args.forest and (args.speed<=0. or args.speed>3.5 or args.count<1):
        parser.error('Invalid speed or case count')
    if args.shaping and (not args.forest or args.speed<=1. or not 0.<args.shaping<=.30):
        parser.error('Use a positive variable-speed smoothing window up to 0.30 s')
    args.folder.mkdir(parents=True)
    if shutil.disk_usage(args.folder).free<30*1024**3:
        raise RuntimeError('Disk limit')
    cases,refs = [],[]
    if args.forest:
        from .transport import make_reference,screened_reference
        from research.capture.stage8.scenarios import draw
        if args.empty or args.maps:
            parser.error('Use --forest only for independent loaded flights')
        forests,rejected = [],[]
        model = read(args.preview_model) if args.preview_model else None
        if args.brake_preview:
            if 'impulse' not in model:
                parser.error('Expected a calibrated impulse response')
            model['brake_preview'] = True
        for level in args.level:
            for index in range(args.index,args.index+args.count):
                scene = read(args.forest/f'{level}-{index:03}.json')
                seed = scene['seed']
                started = perf_counter()
                sprint = False
                try:
                    if args.speed>1.:
                        sprint = args.sprint=='all' or (args.sprint=='sparse' and len(scene['columns'])<100)
                        ref,stats = screened_reference(scene,args.speed,not args.fixed,args.folder.parent,args.cushion[0],
                                                       args.shaping,model,args.rapid,sprint,args.formation,args.pace)
                        stats.update(timing=args.sprint or 'standard',trees=len(scene['columns']))
                        stats.update(preview_model=str(args.preview_model or ''),fit_sample=bool(model and seed in model['ids']),
                                     rapid=args.rapid and stats['speed']>=3.,brake_preview=args.brake_preview)
                    else:
                        ref,stats = make_reference(scene,args.speed,not args.fixed)
                except ValueError as error:
                    if str(error) not in ('dynamics','no_path','swept_envelope') and not str(error).startswith('forecast:'):
                        raise
                    rejected.append(dict(slot=len(rejected),seed=seed,level=level,index=index,reason=str(error),
                                         planning_s=perf_counter()-started))
                    continue
                stats['planning_s'] = perf_counter()-started
                case = draw(seed,index+9,'wide')
                case.update(draw_payload(seed,index+9))
                case.update(stats)
                case.update(start=[*scene['start'],3.2],goal=scene['goal'],yaw=scene['yaw'],level=level,
                            baseline=scene['baseline'],index=index,method='fixed' if args.fixed else 'adaptive',
                            cushion=args.cushion[0],overview=args.overview,ms=args.ms,shaping=.13 if stats.get('sprint') else args.shaping)
                case['terminal_gain'] = args.terminal_gain
                case['formation'] = args.formation or [.55,.16,.28]
                case['pace'] = args.pace or ([2.1,2.1,3.25] if sprint else [1.94,2.12,2.85])
                cases.append(case)
                forests.append(scene['columns'])
                refs.append(ref)
        if args.replay_failures and (args.speed!=1. or args.ms!=2 or args.video_slot is not None):
            parser.error('Failure replays are only defined for the 2 ms low-speed review')
        if args.replay_failures:
            import csv
            with (args.replay_failures/'episodes.csv').open() as stream:
                for row in csv.DictReader(stream):
                    if int(row['passed']):
                        continue
                    scene = read(args.replay_failures.parent/'devmaps'/f"{row['level']}-{int(row['index']):03}.json")
                    case = read(args.replay_failures/'scenes.json')[int(row['slot'])]
                    if case['id']!=scene['seed']:
                        raise ValueError('Replay scene mismatch')
                    ref,stats = make_reference(scene,args.speed,not args.fixed)
                    case.update(stats)
                    case['replay'] = True
                    cases.append(case)
                    forests.append(scene['columns'])
                    refs.append(ref)
            for case in cases:
                case.setdefault('replay',False)
        if rejected:
            save_csv(args.folder/'rejected.csv',rejected)
        if not cases:
            return
        if args.compare_feedback:
            if args.speed<=1. or args.video_slot is not None:
                parser.error('Use paired comparison on variable speed development flights only')
            cases = [dict(case,feedback=gain,feed_scale=scale) for gain,scale in [(1.,1.),(0.,.65)] for case in cases]
            refs,forests = refs*2,forests*2
        else:
            for case in cases:
                case.update(feedback=args.feedback,feed_scale=args.feed_scale)
    for width in (() if args.forest else (1.25,) if len(args.cushion)>1 else (1.25,1.15,1.05,.95)):
        for rate in (args.rates[:1] if width==1.25 else args.rates):
            ref = reference(width,rate,args.speed,args.mode,args.preview)
            for index in range(1 if args.empty else 9*len(args.cushion)):
                variant,group = divmod(index,9)
                case = draw_payload(9510000+group,group)
                case.update(width=width,rate=rate,speed=args.speed,mode=args.mode,cushion=args.cushion[variant],preview=args.preview)
                if args.empty:
                    case.update(shape='empty',mass_kg=0.)
                cases.append(case)
                refs.append(ref)
    if not args.forest:
        forests = None
    if args.maps:
        from .crossing import crossing
        cases,refs,forests = [],[],[]
        for seed,method in [(9540001,'F0'),(9540100,'F0'),(9540100,'F1'),(9540200,'F1')]:
            data = read(args.maps/f'{seed}.json')
            ref,margin = crossing(data['columns'],data['paths'][method])
            for group in (1,4,7):
                case = draw_payload(9510000+group,group)
                cases.append(dict(case,seed=seed,method=method,margin=margin,cushion=args.cushion[0]))
                forests.append(data['columns'])
                refs.append(ref)
    video = args.video_slot is not None
    if video:
        if not forests or args.empty:
            parser.error('Forest recording requires --maps and a loaded scene')
        cases,refs,forests = [[items[args.video_slot]] for items in (cases,refs,forests)]
    write(args.folder/'scenes.json',cases)
    cfg = evaluation_config(len(cases),video,'NetTransport',['task.mode='+('empty' if args.empty else 'loaded'),f'task.sim.dt={args.ms/1000}'])
    if video:
        cfg.viewer.resolution = [1920,1080]
    cfg.task.net,cfg.task.attachment_profile = 'msd','D'
    if not args.empty:
        with open_dict(cfg.task):
            cfg.task.observer,cfg.task.payload_scenarios = 'S4',read(args.folder/'scenes.json')
            cfg.task.forest_preload = bool(args.forest)
    cfg.task.env.max_episode_length = max(len(ref[0]) for ref in refs)-1
    app = init_simulation_app(cfg)
    try:
        fly(cfg,args.folder,cases,refs,not args.empty,forests,video)
    except BaseException as error:
        traceback.print_exc()
        write(args.folder/'abort.json',dict(reason=str(error),allocated=len(cases)))
        raise
    finally:
        app.close()


if __name__=='__main__':
    main()
