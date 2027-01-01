"""Run measurement-driven missions in Isaac Sim 4.1."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from time import perf_counter
import traceback

import numpy as np
from omegaconf import open_dict

from omni_drones import init_simulation_app
from research.capture.stage8.run import fly, fixed_response
from research.common.runtime import evaluation_config, read, write,save_csv
from .mission import observe,scene,woodland
from .planner import plan
from .screen import screen,select
from .update import Replanner
from .clearance import plant,SweptBounds
from .forest import generate
from .robust import portfolio,choices,aligned_profiles


def hold_start(result):
    for key in ('command','empty','reference','force','normal'):
        result[key][375:] = result[key][375]
    for key in ('command','empty','reference'):
        result[key][375:,1:] = 0.
    result['feed'].fill(0.)
    if 'target' in result:
        result['target'][1:] = result['target'][0]
    result.update(mid=0.,entry=625,horizon=625)
    result['turns']['join'] = 625
    result['turns']['rejected'] = True


class Mission:
    def __init__(self,args):
        self.args = args
        self.updates = None
        self.columns = []
        self.suffix = None
        if args.forest and not getattr(args,'through',None):
            self.columns = [generate(args.map_seed+slot,args.forest) for slot in range(args.count)]

    def environment(self,transport,cfg):
        if not self.columns:
            return transport(cfg)
        through = getattr(self.args,'through',None)
        offset = [0.,12.,0.,0.,0.] if through else [6.,0.,0.,0.,0.]
        terrain = getattr(self.args,'terrain',None)
        if terrain:
            offset = np.zeros(5)
        trees = [(columns+offset).tolist() for columns in self.columns]
        class ForestPickup(transport):
            def _post_clone(self):
                super()._post_clone()
                plant(self,trees,terrain=='dense')
        env = ForestPickup(cfg)
        self.monitor = SweptBounds(env,trees,[20.,29.] if through or terrain else None)
        if terrain and self.args.backend=='joint':
            self.monitor.body_samples = []
        if terrain in ('morph-probe','dense'):
            self.monitor.net_samples = []
        return env

    def prepare(self,env,cases,folder):
        empty_offset = None
        if getattr(self.args,'sensor_mode','16pt')=='12pt':
            from omni_drones.planning.net_attachment import PROFILES
            from omni_drones.planning.net_dynamics import CORNERS,REST,equilibrium
            shape = equilibrium(REST[CORNERS],80.,connector=PROFILES['D'])
            empty_offset = np.array([0.,0.,shape[:,2].mean()-shape[CORNERS,2].mean()])
            indices = env.group.corner_indices
            nodes = env.group.net_nodes_view.get_world_poses(clone=False)[0][:,indices]-env.envs_positions[:,None]
        else:
            nodes = env._link_poses()[0]
        nodes = nodes.cpu().numpy()
        bodies = env.drone.get_state()[...,:3].cpu().numpy()
        observations = [observe(case,nodes[slot],bodies[slot],env.max_episode_length,empty_offset) for slot,case in enumerate(cases)]
        if self.args.live_clock:
            from .dynamic import Approach,initialize
            from .screen import model
            model(folder.parent)
            self.hover_centers = np.stack([request['start'] for request,_,_ in observations])
            self.approach = Approach([initialize(case) for case in cases])
            from copy import deepcopy
            self.snapshot = deepcopy(self.approach.channels[0][1])
            env.clearance_monitor = self.monitor
            self.dispatcher = None
            self.executor = ThreadPoolExecutor(1)
            self.start_clock = perf_counter()
            self.future = self.executor.submit(self.build,env,cases,folder,observations)
            return None
        return self.build(env,cases,folder,observations)

    def build(self,env,cases,folder,observations):
        plans,requests,forecasts = [],[],[]
        terrain = getattr(self.args,'terrain',None)
        if self.args.motion:
            from .dynamic import Approach,initialize,intercept
            from .fast_intercept import solve,stop_margin
            selected = []
            if not self.args.live_clock:
                self.approach = Approach([initialize(case) for case in cases])
            for slot,(request,_,_) in enumerate(observations):
                tracker = self.snapshot if self.args.live_clock else self.approach.channels[slot][1]
                started = perf_counter()
                try:
                    options = intercept(request,tracker,alternatives=True)
                    if terrain=='slalom':
                        for option in options:
                            exit_y = option['target'][1]+10.8*np.sin(option['bearing'])
                            option['goal'][1] = max(option['goal'][1],exit_y+.55)
                    if not terrain:
                        for option in options:
                            option['goal'] = option['target']+16.*np.array([np.cos(option['bearing']),np.sin(option['bearing']),0.])
                            option['goal'][2] = 3.65
                    proposal = dict(options[0],alternatives=options[1:])
                except ValueError as error:
                    proposal = dict(request,target=np.array([0.,-11.7,3.2]),goal=np.array([0.,-.6,3.2]),reject=str(error))
                counts = env.max_episode_length+1
                observations[slot] = proposal,np.tile(proposal['target'],(counts,1)),np.zeros(counts)
                self.approach.events.append(dict(slot=slot,initial_ms=(perf_counter()-started)*1000,ca=float(tracker.mu[1])))
                if 'reject' in proposal:
                    clean = {key:value for key,value in proposal.items() if key!='reject'}
                    result = plan(**clean,method=self.args.planner,control=self.args.control)
                    forecast = dict(feasible=0,ingress_error=proposal['reject'])
                else:
                    result,forecast = solve(folder.parent,proposal,self.args.planner,self.args.control,
                                            self.args.portfolio,self.args.plan_budget-.03)
                    if result is None:
                        result = plan(request['start'],np.array([0.,-11.7,3.2]),request['yaw'],np.array([0.,-.6,3.2]),
                                      self.args.planner,self.args.control)
                forecast['screen_ms'] = 1000*(perf_counter()-started)
                if forecast['feasible']==9:
                    columns = self.columns[slot] if self.columns else None
                    forecast['brake_margin'] = float(stop_margin(result,columns))
                    if forecast['brake_margin']<=0.:
                        forecast['ingress_error'] = 'braking'
                forecast['ready_ms'] = 1000*(perf_counter()-started)
                if forecast['ready_ms']>1000*self.args.plan_budget:
                    forecast['ingress_error'] = 'release_deadline'
                selected.append((result,forecast))
            if self.args.live_clock:
                self.screened_s = forecast['screen_ms']/1000.
        elif terrain:
            for request,_,_ in observations:
                target = request['target']
                direction = target[:2]-request['start'][:2]
                east = target[0]+10.8*direction[0]/np.linalg.norm(direction)
                request['goal'] = np.array([east,-.6,3.2])
        if getattr(self.args,'through',None):
            from .through import entrance,join
            for (request,_,_),scene_map in zip(observations,self.layouts):
                request['goal'] = entrance(scene_map,request)
        if self.args.portfolio and not self.args.motion:
            from .screen import model
            model(folder.parent)
            def candidates(request):
                result,forecast = portfolio(folder.parent,request,self.args.planner,self.args.control,self.args.portfolio)
                if result is None:
                    result = plan(**request,method=self.args.planner,control=self.args.control)
                    forecast = dict(feasible=0,ingress_error='No safe initial command')
                    hold_start(result)
                return result,forecast
            with ThreadPoolExecutor(max_workers=5) as pool:
                selected = list(pool.map(candidates,(packet[0] for packet in observations)))
            if self.args.live_clock:
                self.screened_s = perf_counter()-self.start_clock
                if self.screened_s>self.args.plan_budget:
                    for _,forecast in selected:
                        forecast['ingress_error'] = 'launch_deadline'
        for slot,case in enumerate(cases):
            request,measurements,ages = observations[slot]
            columns = self.columns[slot] if self.columns else None
            if self.args.portfolio:
                result,forecast = selected[slot]
            elif self.args.candidates:
                result,forecast = select(folder.parent,request,self.args.planner,self.args.control,self.args.candidates)
            else:
                result = plan(**request,method=self.args.planner,control=self.args.control,columns=columns,adaptive=self.args.contract)
                forecast = screen(folder.parent,request,result)
            if getattr(self.args,'through',None):
                layout = self.layouts[slot]
                portals = [layout['start']]
                if self.args.align:
                    others = [point for point in layout['portals'] if point!=layout['start']]
                    portals.extend(sorted(others,key=lambda point:abs(point[0]-layout['start'][0]))[:2])
                attempts = []
                for index,portal in enumerate(portals):
                    if index:
                        layout['start'] = portal
                        request['goal'][0] = portal[0]
                        result,forecast = candidates(request)
                    attempts.append(dict(portal=portal,feasible=forecast['feasible'],elapsed_ms=result['elapsed_ms']))
                    if forecast['feasible']!=9:
                        continue
                    try:
                        join(result,request,layout,self.args.forest_pace)
                        attempts[-1]['forest_speed'] = result['forest_stats']['speed']
                        break
                    except ValueError as error:
                        attempts[-1]['reason'] = str(error)
                        forecast.update(ingress_error=str(error))
                result['elapsed_ms'] = sum(item['elapsed_ms'] for item in attempts)
                forecast['portals'] = attempts
                if (self.args.events or self.args.redirect_review) and 'forest_entry' in result:
                    from .through import extend_mission
                    result['arrival_tick'] = result['horizon']
                    extend_mission(result,env.max_episode_length)
            if terrain:
                yaw = request['yaw']
                result['forest_yaw'] = yaw+(result['angle']-yaw+np.pi/4)%(np.pi/2)-np.pi/4
                result['dynamic_intercept'] = bool(self.args.motion)
                result['accelerated_intercept'] = abs(request.get('accel',0.))>.05
                result['forest_entry'] = result['entry']-40 if self.args.flying_join else result['horizon']-125
                indices = np.arange(env.max_episode_length+1).clip(max=result['horizon'])
                for key in ('reference','command','force','normal','empty','feed','braking'):
                    result[key] = result[key][indices]
                result['horizon'] = env.max_episode_length
                goals = np.array([case['goal']])
                result['turns']['corridor'] = goals if self.args.flying_join else np.vstack((result['turns']['corridor'],goals))
                if terrain=='morph-probe':
                    from .morph import probe_morph
                    probe_morph(result)
                    case['goal'] = result['reference'][-1,0].tolist()
                    result['turns']['corridor'] = np.asarray([case['goal']])
                elif self.args.live_clock and self.args.wall_clock and forecast['feasible']==9 and 'ingress_error' not in forecast:
                    from .known import join
                    suffix = dict(result,**{key:result[key].copy() for key in ('command','reference','force')})
                    result['joint'] = True
                    self.pending_plan = suffix
                    self.suffix = self.executor.submit(join,suffix,columns,goals[0],self.args.forest_pace,'joint',terrain=='dense')
                elif self.args.map_mode=='known' and 'ingress_error' not in forecast and (forecast['feasible']==9 or
                        terrain=='dense' and self.args.phase=='diagnostic'):
                    from .known import join as global_join
                    started = perf_counter()
                    try:
                        stats = global_join(result,columns,goals[0],self.args.forest_pace,self.args.backend,terrain=='dense')
                        result['forest_stats'] = forecast['forest_stats'] = stats
                        result['elapsed_ms'] += stats['elapsed_ms']
                    except ValueError as error:
                        forecast['ingress_error'] = str(error)
                        forecast['failed_suffix_ms'] = 1000.*(perf_counter()-started)
                        result['elapsed_ms'] += forecast['failed_suffix_ms']
            forecasts.append(forecast)
            if result['horizon']>env.max_episode_length:
                raise ValueError('Mission exceeds preallocated sensor buffer')
            case['speed'] = result['speed']
            result.update(target=measurements,age=ages)
            if self.args.motion:
                result['aim'] = request['target'].copy()
                result['initial_ca'] = self.approach.events[slot]['ca']
                result['release_tick'] = int(np.ceil(forecast['ready_ms']/8.))
            result['settle_gain'] = self.args.control['settle_gain']
            result['drop_limit'] = self.args.control['drop_limit']
            plans.append(result)
            requests.append(dict(scene=case['id'],**{key:np.asarray(value).tolist() for key,value in request.items()},
                             **{key:result[key] for key in ('angle','speed','elapsed_ms','horizon','entry')}))
        self.forecasts = forecasts
        write(folder/'requests.json',requests)
        write(folder/'prediction.json',forecasts)
        write(folder/'scenes.json',cases)
        withheld = [(terrain not in ('morph-probe','dense') or self.args.phase!='diagnostic') and row['feasible']!=9
                    or 'ingress_error' in row for row in forecasts]
        if (self.args.phase=='review' or self.args.align or getattr(self.args,'through',None)) and any(withheld):
            rejected = []
            for slot,forecast in enumerate(forecasts):
                if withheld[slot]:
                    hold_start(plans[slot])
                    if terrain:
                        plans[slot]['horizon'] = env.max_episode_length
                    rejected.append(dict(slot=slot,scene=cases[slot]['id'],planned=0,passed=0,
                                         reason=forecast.get('ingress_error','prediction')))
            save_csv(folder/'rejected.csv',rejected)
            print('WITHHELD',len(rejected),'of',len(plans),flush=True)
        if self.columns:
            write(folder/'maps.json',[columns.tolist() for columns in self.columns])
            if getattr(self.args,'through',None):
                write(folder/'layouts.json',self.layouts)
            if not self.args.live_clock:
                env.clearance_monitor = self.monitor
                self.monitor.horizons = env.start.new_tensor([result['horizon']*env.substeps for result in plans])
            if getattr(self.args,'through',None):
                self.monitor.entry_ticks = env.start.new_tensor([result.get('forest_entry',env.max_episode_length+1)*env.substeps for result in plans])
        self.dispatcher = None
        if terrain:
            if self.args.map_mode=='known':
                from .known import Flight,BOUNDS
                queue = None
                if self.args.events or self.args.replan_loaded:
                    from .through import retarget
                    layouts = [dict(columns=trees,start=request['goal'][:2]) for trees,request in zip(self.columns,requests)]
                    queue = retarget(self.args,env,plans,layouts,requests,np.zeros(3),BOUNDS)
                self.dispatcher = Flight(self.args,cases,plans,queue)
            else:
                from .blind import Flight
                self.dispatcher = Flight(self.args,cases,self.columns,plans=plans)
        elif getattr(self.args,'events',None) or getattr(self.args,'redirect_review',False):
            from .through import retarget
            self.dispatcher = retarget(self.args,env,plans,self.layouts,requests)
        if self.args.planner=='P2':
            self.updates = Replanner(plans)
        print('PLANNED',len(plans),requests[0],flush=True)
        if self.args.live_clock:
            plans[0]['ready_s'] = perf_counter()-self.start_clock
            plans[0]['release_tick'] = int(np.ceil(plans[0]['ready_s']/.008))
            forecasts[0]['ready_ms'] = plans[0]['ready_s']*1000
            if self.args.wall_clock and plans[0]['ready_s']>self.args.plan_budget:
                hold_start(plans[0])
                plans[0]['horizon'] = env.max_episode_length
                forecasts[0]['ingress_error'] = 'release_deadline'
        return plans

    def install_suffix(self,tick,plans,path,command,force,camera):
        from research.capture.stage7.reference import DT
        plan = plans[0]
        begin = plan['forest_entry']+16
        if tick+64>=begin or plan['turns'].get('rejected') or plan.get('retargeted'):
            self.forecasts[0]['suffix_error'] = 'deadline'
            self.suffix = None
            return
        if not self.suffix.done():
            return
        try:
            stats = self.suffix.result()
        except ValueError as error:
            self.forecasts[0]['suffix_error'] = str(error)
            self.suffix = None
            return
        if tick*DT<plan['ready_s']+stats['elapsed_ms']/1000:
            return
        suffix = self.pending_plan
        for key,buffer in [('reference',path),('command',command),('force',force)]:
            plan[key][begin:] = suffix[key][begin:]
            buffer[begin:len(plan[key]),0] = buffer.new_tensor(plan[key][begin:])
            buffer[len(plan[key]):,0] = buffer[len(plan[key])-1,0]
        for key in ('forest_heading','forest_spans','forest_check','forest_bridge','forest_margin','arrival_tick','morph'):
            plan[key] = suffix[key]
        plan['forest_stats'] = stats
        plan['elapsed_ms'] += stats['elapsed_ms']
        self.forecasts[0].update(forest_stats=stats,installed_tick=tick)
        pilot = self.dispatcher.pilots[0]
        pilot.status,pilot.arrival,pilot.span,pilot.heading = 'global',plan['arrival_tick'],plan['forest_spans'],plan['forest_heading']
        pilot.events.append(dict(mode='global',tick=tick,preflight_ms=stats['elapsed_ms']))
        if camera:
            camera.route = path[:plan['horizon']+1:8,0,0]+camera.env.envs_positions[0]
        self.suffix = None

    def finish(self,rows,plans,data,raw,missed,folder):
        if self.args.motion:
            write(folder/'intercepts.json',self.approach.events)
            if self.approach.posterior:
                save_csv(folder/'posterior.csv',self.approach.posterior)
            write(folder/'prediction.json',self.forecasts)
        if self.columns and self.monitor.net_samples is not None:
            from research.capture.stage8.run import host_trace
            np.savez_compressed(folder/'net-substeps.npz',points=host_trace(self.monitor.net_samples),
                                dt=self.args.ms/1000.)
            self.monitor.net_samples.clear()
        if self.columns and self.monitor.body_samples:
            from research.capture.stage8.run import host_trace
            from .lidar_review import body_gap
            positions = host_trace(self.monitor.body_samples)
            self.monitor.body_samples.clear()
            for slot,row in enumerate(rows):
                other = float(self.monitor.non_body[slot])
                body = body_gap(positions[:,slot],self.columns[slot])-.002
                row.update(nonbody_gap=other,body_substep_gap=body,refined_gap=min(other,body))
        if self.updates:
            self.updates.close()
            write(folder/'updates.json',self.updates.events)
        for row,result,braked in zip(rows,plans,missed.tolist()):
            row['planned'] = int(not result['turns'].get('rejected',False))
            row.update(heading=result['angle'],planning_ms=result['elapsed_ms'],empty_brake=int(braked),
                       end_loaded=int(row['settled'] and row['payload_end']))
            if self.columns:
                slot = row['slot']
                row.update(min_gap=float(self.monitor.closest[slot]),gate_span=float(self.monitor.envelope[slot]),
                           first_unsafe=float(self.monitor.first[slot]),map_seed=self.args.map_seed+slot)
                if getattr(self.args,'terrain',None):
                    row.update(map_seed=row['scene'],entry_tick=result['forest_entry'],
                               final_goal=self.dispatcher.pilots[slot].goal.tolist())
                    self.dispatcher.score(slot,row,data[:,slot])
                if getattr(self.args,'through',None):
                    entry = result.get('forest_entry')
                    row.update(map_seed=self.layouts[slot]['seed'],entry_tick=entry,
                               entry_speed=float(np.linalg.norm(data[entry-1,slot,3:6])) if entry and entry<=len(data) else None,
                               final_goal=result['reference'][-1,0].tolist())
                    if self.dispatcher:
                        events = [event for event in self.dispatcher.events if event['slot']==slot]
                        count = sum(event['status']=='switched' for event in events)
                        statuses = [event['status'] for event in events]
                        mode = events[0].get('mode','script') if events else 'none'
                        valid = count>0 and all(status in ('switched','superseded','invalid_goal') for status in statuses)
                        if mode=='reject':
                            valid &= statuses==['invalid_goal','invalid_goal','switched']
                        if mode in ('change','continue'):
                            valid &= all(status in ('switched','superseded') for status in statuses)
                        for event in events:
                            if event['status']!='switched':
                                continue
                            event['world_goal'] = (np.asarray(event['goal'])+[0.,12.,0.]).tolist()
                            begin = event['switch']-2
                            speeds = np.linalg.norm(data[begin:begin+500,slot,3:6],axis=1)
                            if len(speeds)==500:
                                event['minimum_speed_4s'] = float(speeds.min())
                            if event.get('mode')!='continue':
                                continue
                            tick = event['tick']-1
                            before = data[tick-314:tick,slot]
                            target = np.array(event['previous_goal'])+[0.,12.,0.]
                            distance = np.linalg.norm(before[:,6:9]+[0.,0.,.187]-target,axis=1)
                            arrived = len(before)==314 and distance[:64].max()<=.3 and distance[64:].max()<=.45
                            steps = 8//self.args.ms
                            support = raw[(tick-314)*steps:tick*steps,slot,4]
                            event['prior_arrival'] = bool(arrived and len(support)==314*steps and support.all() and
                                                          np.linalg.norm(before[:,0:3]-target,axis=1)[64:].max()<=.45)
                            valid &= event['prior_arrival']
                        row.update(target_updates=count,redirect_mode=mode,redirect_pass=int(row['passed'] and valid))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--base',type=int,default=9511000)
    parser.add_argument('--motion',choices=['cruise','descent','ballistic','mixed'])
    parser.add_argument('--wall-clock',action='store_true')
    parser.add_argument('--live-clock',action='store_true')
    parser.add_argument('--plan-budget',type=float,default=1.45)
    parser.add_argument('--count',type=int,default=9)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--ms',type=int,choices=(1,2),default=2)
    parser.add_argument('--planner',choices=['P0','P1','P2'],default='P1')
    parser.add_argument('--phase',choices=['diagnostic','review'],default='diagnostic')
    parser.add_argument('--impact',type=Path)
    parser.add_argument('--yield-profile',type=Path)
    parser.add_argument('--candidates',type=Path)
    parser.add_argument('--portfolio',type=Path)
    parser.add_argument('--impact-gain',type=float,default=0.)
    parser.add_argument('--phase-gain',type=float,default=0.)
    parser.add_argument('--damping',type=float,default=0.)
    parser.add_argument('--unload',type=float,default=0.)
    parser.add_argument('--forest',choices=['F1','F2','F3'])
    parser.add_argument('--through',type=Path)
    parser.add_argument('--map-mode',choices=['known','unknown'],help='Global MINCO with a prior map or rolling lidar-only navigation')
    parser.add_argument('--terrain',choices=['natural','narrow','blocked','slalom','oblique','regression','morph-probe','dense'])
    parser.add_argument('--dense-scenes',type=Path)
    parser.add_argument('--sphere-min',type=float,choices=(.28,.30,.32),default=.28)
    parser.add_argument('--backend',choices=['legacy','fixed','joint'],default='legacy')
    parser.add_argument('--sensor-mode',choices=('16pt','12pt'),default='16pt')
    parser.add_argument('--sensor-calibration',type=Path,help='Override the 12-point mechanics calibration')
    parser.add_argument('--replan-loaded',action='store_true',help='Re-solve the joint suffix after the weighing window')
    parser.add_argument('--agile',type=float,help='Load-aware cruise ceiling (m/s)')
    parser.add_argument('--flying-join',action='store_true',help='Start local planning during pickup braking')
    parser.add_argument('--detour',action='store_true',help='Start with shorter legs and extend search if the local window is disconnected')
    parser.add_argument('--recoil-gain',type=float,default=0.)
    parser.add_argument('--anticipatory',action='store_true')
    parser.add_argument('--policy',choices=['B0','B1','B2','B3'])
    parser.add_argument('--events',type=Path)
    parser.add_argument('--redirect-review',action='store_true')
    parser.add_argument('--seconds',type=float)
    parser.add_argument('--probe-seconds',type=float,help='Unscored capture-only diagnostic, with segment forces')
    parser.add_argument('--compliance',choices=('legacy','coupled','phase','predictive'),default='legacy')
    parser.add_argument('--density',type=int,choices=(1,2,3),default=1)
    parser.add_argument('--payload-index',type=int,help='Replay the payload slot of a screened map in a single flight')
    parser.add_argument('--expanded',action='store_true')
    parser.add_argument('--align',action='store_true',help='Shape the empty-net transfer before high-speed interception')
    parser.add_argument('--approach-mode',choices=['standard','early','direct','balanced'],default='standard')
    parser.add_argument('--rebound',action='store_true',help='Include post-impact trim and compact sphere stress cases')
    parser.add_argument('--catch-relief',action='store_true',help='Anticipate front rebound from measured rear loading')
    parser.add_argument('--forest-pace',type=float,help='Use compensated forest transport at this speed cap in m/s')
    parser.add_argument('--map-seed',type=int,default=9540001)
    parser.add_argument('--contract',action='store_true')
    parser.add_argument('--video',action='store_true')
    view = parser.add_mutually_exclusive_group()
    view.add_argument('--overview',action=argparse.BooleanOptionalAction)
    view.add_argument('--follow-3d',action='store_true',help='Wide oblique tracking camera (default for --through --video)')
    args = parser.parse_args(argv)
    if args.wall_clock and not args.live_clock:
        parser.error('Wall-clock mapping requires --live-clock')
    if args.live_clock and (not args.motion or not args.terrain or args.events or args.replan_loaded or args.map_mode!='known' or args.count!=1):
        parser.error('Continuous launch requires one dynamic known-map mission without redirects')
    if args.sensor_mode=='12pt' and args.sensor_calibration is None:
        args.sensor_calibration = Path(__file__).resolve().parents[3]/'cfg/net/perimeter_observer.json'
    if args.sensor_mode=='12pt' and not (args.sensor_calibration and args.compliance=='predictive' and
            ((args.motion and not args.terrain) or (args.map_mode=='known' and args.backend=='joint' and args.terrain))):
        parser.error('12pt requires calibrated known-map joint pickup with predictive compliance')
    if args.motion and (not args.align or args.phase!='review' or args.through or args.forest
                        or (args.terrain and (args.map_mode!='known' or args.backend!='joint'))):
        parser.error('Dynamic review requires aligned open flight or known joint terrain')
    if bool(args.dense_scenes)!=(args.terrain=='dense'):
        parser.error('Dense terrain requires a screened scene list')
    if args.terrain in ('morph-probe','dense') and not (args.map_mode=='known' and args.backend in ('fixed','joint')):
        parser.error('Compact sphere trials require the known-map joint or fixed backend')
    if args.replan_loaded and args.backend!='joint':
        parser.error('Load-aware suffix requires joint planning')
    if (args.backend!='legacy' or args.terrain=='oblique') and not (args.terrain and args.map_mode=='known'):
        parser.error('Joint and fixed comparisons require known terrain')
    if args.probe_seconds and (args.video or not args.terrain or not 0 < args.probe_seconds < (args.seconds or 80.)):
        parser.error('Capture probe requires a non-video terrain run shorter than the mission')
    if args.map_mode=='known':
        if not (args.terrain or args.through) or args.policy or args.agile or args.detour:
            parser.error('Known map requires --terrain or --through without a local policy')
        args.policy = 'global'
        if args.terrain:
            args.flying_join = True
            if args.forest_pace is None:
                args.forest_pace = 3.
    elif args.map_mode=='unknown' and (not args.terrain or args.policy in ('B0','B3')):
        parser.error('Unknown map requires --terrain with sensor policy B1 or B2')
    if not args.policy:
        args.policy = 'B2'
    if not args.map_mode:
        if args.through:
            args.map_mode = 'known'
            args.policy = 'global'
        elif args.terrain:
            args.map_mode = 'local_oracle' if args.policy in ('B0','B3') else 'unknown'
    if args.approach_mode!='standard' and not args.align:
        parser.error('Use --align for overlapping approaches')
    if args.terrain and (not args.align or args.through or args.forest or args.redirect_review):
        parser.error('Random terrain requires --align without a preselected forest or route')
    if args.terrain and not args.seconds:
        args.seconds = 80.
    if args.terrain=='regression' and (args.count!=24 or args.index or args.base!=11600000):
        parser.error('Stage 11 regression uses the original 24 scenes at base 11600000')
    if args.agile is not None and (not args.terrain or not 1.3<=args.agile<=3.5 or args.policy not in ('B2','B3')):
        parser.error('Use adaptive lidar missions at 1.3 to 3.5 m/s')
    if args.flying_join and not args.terrain:
        parser.error('Flying join requires --terrain')
    if args.follow_3d and not (args.video and (args.through or args.terrain)):
        parser.error('Use --follow-3d with a forest mission and --video')
    if args.overview is None:
        args.follow_3d = bool(args.video and (args.through or args.terrain))
        args.overview = not args.follow_3d
    if args.rebound and not args.align:
        parser.error('Post-impact shaping requires --align')
    if args.payload_index is not None and (not args.through or args.count!=1 or args.payload_index<0):
        parser.error('Use one through mission for a payload slot replay')
    if args.forest_pace is not None and (args.map_mode!='known' or not 1.1<=args.forest_pace<=3.5):
        parser.error('Compensated transport requires known map and a speed cap between 1.1 and 3.5 m/s')
    if args.events and args.map_mode!='known':
        parser.error('Capture events require known map')
    if args.redirect_review and (not args.through or args.count!=18 or args.events):
        parser.error('Use 18 new full missions per density for redirect review')
    if args.seconds and (not (args.events or args.terrain) or args.seconds<(30. if args.terrain else 12.)):
        parser.error('Fixed duration requires events (12 s minimum) or sensor flight (30 s minimum)')
    if args.count<1 or (args.video and args.count!=1):
        parser.error('Use one scene per recording')
    if args.phase=='review' and args.base<9570000:
        parser.error('Reserve fresh scenes for review')
    if args.candidates:
        if args.forest or args.yield_profile or args.impact:
            parser.error('Candidate comparison uses the unmodified open-field approach')
        args.candidates = [row['impact'] for row in read(args.candidates) if len(row['impact'])==6]
    if args.align:
        if args.forest or args.expanded or args.portfolio or args.candidates or args.yield_profile or args.impact or args.planner=='P0':
            parser.error('Aligned interception requires P1/P2 and its own impact profiles')
        args.portfolio = aligned_profiles(args.rebound)
    elif args.through:
        if args.forest or args.portfolio or args.planner=='P0' or args.candidates:
            parser.error('Full missions use the measured P1/P2 approach with random maps')
        baseline = read(Path('quality_reports/26-12-28-net_autonomous_capture/review/config.json'))
        args.portfolio = baseline['portfolio'] if args.expanded else baseline['portfolio'][:6]
    elif args.expanded:
        if args.forest or args.portfolio or args.candidates or args.yield_profile or args.impact:
            parser.error('Expanded open-field search is incompatible with other profile selections')
        args.portfolio = read(Path('quality_reports/26-12-28-net_autonomous_capture/review/config.json'))['portfolio']
    elif args.portfolio:
        if args.forest or args.yield_profile or args.impact or args.candidates or args.planner!='P0':
            parser.error('Use P0 without another adjustment for robust search')
        seed = [row['profile'] for row in read(args.portfolio) if row['feasible']==9]
        profiles = choices(6)
        args.portfolio = [profiles[0],*seed,*profiles[1:]]
    return args


def main():
    args = parse_args()
    folder = args.output
    folder.mkdir(parents=True)
    if shutil.disk_usage(folder).free<30*1024**3:
        raise RuntimeError('Disk limit')
    baseline = read(Path('quality_reports/26-12-27-net_stage78_generalization/response/control.json'))
    args.control = {key:baseline[key] for key in ('response_gain','response_weights')}
    args.control['phase_gain'] = args.phase_gain
    args.control['align'] = args.align
    args.control['approach_mode'] = args.approach_mode
    args.control['rebound'] = args.rebound
    args.control['settle_gain'] = args.damping
    args.control['drop_limit'] = args.unload
    if args.terrain in ('morph-probe','dense'):
        args.control['sphere_diameters'] = np.linspace(args.sphere_min,.32,3).tolist()
    if args.motion:
        args.control['sphere_diameters'] = [.30,.31,.32]
    if args.impact:
        args.control['impact'] = read(args.impact)[0]['impact']
        args.impact = str(args.impact)
    if args.yield_profile:
        args.control['yield_profile'] = read(args.yield_profile)[0]['impact']
        args.yield_profile = str(args.yield_profile)
    write(folder/'config.json',dict(vars(args),output=str(folder),events=str(args.events or ''),through=str(args.through or ''),
                                  dense_scenes=str(args.dense_scenes or ''),sensor_calibration=str(args.sensor_calibration or ''),
                                  route='autonomous'))
    args.method,args.route,args.mode,args.net,args.attachment_profile = 'M3','autonomous','loaded','msd','D'
    args.preload,args.variant,args.shared_nodes,args.level = True,4,False,7
    args.contact_model = 'smooth'
    args.train,args.compare,args.checkpoint,args.lag = False,None,None,0
    args.response_model = fixed_response(args.control)
    for key in ('clearance','bend_gain','yield_mm','pitch_mm','fast_pitch_mm','release_lead_ms','heave_gain',
                'lift_lead_ms','inward_mm','preview_hold','axial_gain','response_gain','bow_mm','settle_gain','drop_limit'):
        setattr(args,key,None)
    generator = woodland if args.forest else scene
    cases = []
    mission = Mission(args)
    if args.terrain:
        from .woodland import worlds
        cases,mission.columns = worlds(args,True)
        args.forest,args.level = args.terrain,9 if args.map_mode=='known' else 14 if args.agile else 12 if args.anticipatory else 11
    elif args.through:
        from .through import layout
        cases,mission.layouts,screening = [],[],[]
        for source in sorted(args.through.glob(f'{args.density}-*.json')):
            index = int(source.stem.split('-')[1])
            if index<args.index:
                continue
            try:
                slot = len(cases)+args.index if args.payload_index is None else args.payload_index
                case,scene_map = layout(source,args.base+index,slot)
            except ValueError as error:
                screening.append(dict(map=source.name,reason=str(error)))
                continue
            cases.append(dict(case,speed=4.97))
            mission.layouts.append(scene_map)
            mission.columns.append(np.asarray(scene_map['columns']))
            if len(cases)==args.count:
                break
        write(folder/'screening.json',screening)
        write(folder/'layouts.json',mission.layouts)
        if len(cases)!=args.count:
            raise ValueError('Insufficient connected maps')
        args.forest = f'F{args.density}'
        args.level = 9
    else:
        cases = [dict(generator(args.base+index,index),speed=4.97) for index in range(args.index,args.index+args.count)]
    if args.motion:
        from .dynamic import scenario
        if not args.terrain:
            from .woodland import sample
            cases = [sample(args.base+index,index,'natural',True)[0] for index in range(args.index,args.index+args.count)]
        for index,case in enumerate(cases,args.index):
            kind = args.motion
            if kind=='mixed':
                kind = np.random.default_rng(args.base).permutation(['cruise','descent','ballistic','switch','switch','cruise'])[index%6]
            scenario(case,index,kind in ('descent','ballistic'),kind=='ballistic')
            if kind=='switch':
                random = np.random.default_rng(case['id']+713)
                case.update(switch_s=round(random.uniform(7.0,7.5),2),late_az=float(random.uniform(-.15,-.10)))
        args.motion = True
    cfg = evaluation_config(len(cases),args.video,'NetTransport',['task.mode=loaded',f'task.sim.dt={args.ms/1000}'])
    cfg.task.net,cfg.task.attachment_profile = 'msd','D'
    with open_dict(cfg.task):
        cfg.task.pickup,cfg.task.observer,cfg.task.payload_scenarios = True,'S4',cases
    cfg.task.env.max_episode_length = 10000 if args.through else 7000 if args.forest else 6000
    if args.seconds:
        cfg.task.env.max_episode_length = round(args.seconds/.008)
    if args.video:
        cfg.viewer.resolution = [1920,1080]
        cfg.task.origin = cases[0]['start']
        cfg.task.target.position_m = cases[0]['center']
    if args.motion:
        from .screen import model
        model(folder.parent)
    app = init_simulation_app(cfg)
    try:
        fly(cfg,args,cases,None,folder,mission)
    except BaseException as error:
        traceback.print_exc()
        write(folder/'abort.json',dict(reason=str(error),allocated=len(cases)))
        raise
    finally:
        if getattr(mission,'dispatcher',None):
            mission.dispatcher.close()
        app.close()


if __name__=='__main__':
    main()
