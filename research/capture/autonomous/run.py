"""Run measurement-driven missions in Isaac Sim 4.1."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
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
    result['target'][1:] = result['target'][0]
    result.update(mid=0.,entry=625,horizon=625)
    result['turns']['join'] = 625
    result['turns']['rejected'] = True


class Mission:
    def __init__(self,args):
        self.args = args
        self.updates = None
        self.columns = []
        if args.forest and not getattr(args,'through',None):
            self.columns = [generate(args.map_seed+slot,args.forest) for slot in range(args.count)]

    def environment(self,transport,cfg):
        if not self.columns:
            return transport(cfg)
        through = getattr(self.args,'through',None)
        offset = [0.,12.,0.,0.,0.] if through else [6.,0.,0.,0.,0.]
        trees = [(columns+offset).tolist() for columns in self.columns]
        class ForestPickup(transport):
            def _post_clone(self):
                super()._post_clone()
                plant(self,trees)
        env = ForestPickup(cfg)
        self.monitor = SweptBounds(env,trees,[20.,29.] if through else None)
        return env

    def prepare(self,env,cases,folder):
        nodes = env._link_poses()[0].cpu().numpy()
        bodies = env.drone.get_state()[...,:3].cpu().numpy()
        plans,requests,forecasts = [],[],[]
        observations = [observe(case,nodes[slot],bodies[slot],env.max_episode_length) for slot,case in enumerate(cases)]
        if getattr(self.args,'through',None):
            from .through import entrance,join
            for (request,_,_),scene_map in zip(observations,self.layouts):
                request['goal'] = entrance(scene_map,request)
        if self.args.portfolio:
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
            forecasts.append(forecast)
            if result['horizon']>env.max_episode_length:
                raise ValueError('Mission exceeds preallocated sensor buffer')
            case['speed'] = result['speed']
            result.update(target=measurements,age=ages)
            result['settle_gain'] = self.args.control['settle_gain']
            result['drop_limit'] = self.args.control['drop_limit']
            plans.append(result)
            requests.append(dict(scene=case['id'],**{key:np.asarray(value).tolist() for key,value in request.items()},
                             **{key:result[key] for key in ('angle','speed','elapsed_ms','horizon','entry')}))
        write(folder/'requests.json',requests)
        write(folder/'prediction.json',forecasts)
        write(folder/'scenes.json',cases)
        withheld = [row['feasible']!=9 or 'ingress_error' in row for row in forecasts]
        if (self.args.phase=='review' or self.args.align or getattr(self.args,'through',None)) and any(withheld):
            rejected = []
            for slot,forecast in enumerate(forecasts):
                if withheld[slot]:
                    hold_start(plans[slot])
                    rejected.append(dict(slot=slot,scene=cases[slot]['id'],planned=0,passed=0,
                                         reason=forecast.get('ingress_error','prediction')))
            save_csv(folder/'rejected.csv',rejected)
            print('WITHHELD',len(rejected),'of',len(plans),flush=True)
        if self.columns:
            write(folder/'maps.json',[columns.tolist() for columns in self.columns])
            if getattr(self.args,'through',None):
                write(folder/'layouts.json',self.layouts)
            env.clearance_monitor = self.monitor
            self.monitor.horizons = env.start.new_tensor([result['horizon']*env.substeps for result in plans])
            if getattr(self.args,'through',None):
                self.monitor.entry_ticks = env.start.new_tensor([result.get('forest_entry',env.max_episode_length+1)*env.substeps for result in plans])
        self.dispatcher = None
        if getattr(self.args,'events',None) or getattr(self.args,'redirect_review',False):
            from .through import retarget
            self.dispatcher = retarget(self.args,env,plans,self.layouts,requests)
        if self.args.planner=='P2':
            self.updates = Replanner(plans)
        print('PLANNED',len(plans),requests[0],flush=True)
        return plans

    def finish(self,rows,plans,data,raw,missed,folder):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--base',type=int,default=9511000)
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
    parser.add_argument('--events',type=Path)
    parser.add_argument('--redirect-review',action='store_true')
    parser.add_argument('--seconds',type=float)
    parser.add_argument('--density',type=int,choices=(1,2,3),default=1)
    parser.add_argument('--payload-index',type=int,help='Replay the payload slot of a screened map in a single flight')
    parser.add_argument('--expanded',action='store_true')
    parser.add_argument('--align',action='store_true',help='Shape the empty-net transfer before high-speed interception')
    parser.add_argument('--rebound',action='store_true',help='Include post-impact trim and compact sphere stress cases')
    parser.add_argument('--catch-relief',action='store_true',help='Anticipate front rebound from measured rear loading')
    parser.add_argument('--forest-pace',type=float,help='Use compensated forest transport at this speed cap in m/s')
    parser.add_argument('--map-seed',type=int,default=9540001)
    parser.add_argument('--contract',action='store_true')
    parser.add_argument('--video',action='store_true')
    view = parser.add_mutually_exclusive_group()
    view.add_argument('--overview',action=argparse.BooleanOptionalAction)
    view.add_argument('--follow-3d',action='store_true',help='Wide oblique tracking camera (default for --through --video)')
    args = parser.parse_args()
    if args.follow_3d and not (args.video and args.through):
        parser.error('Use --follow-3d with --through and --video')
    if args.overview is None:
        args.follow_3d = bool(args.video and args.through)
        args.overview = not args.follow_3d
    if args.rebound and not args.align:
        parser.error('Post-impact shaping requires --align')
    if args.payload_index is not None and (not args.through or args.count!=1 or args.payload_index<0):
        parser.error('Use one through mission for a payload slot replay')
    if args.forest_pace is not None and (not args.through or not 1.1<=args.forest_pace<=3.5):
        parser.error('Compensated transport requires --through and a speed cap between 1.1 and 3.5 m/s')
    if args.events and not args.through:
        parser.error('Capture events require --through')
    if args.redirect_review and (not args.through or args.count!=18 or args.events):
        parser.error('Use 18 new full missions per density for redirect review')
    if args.seconds and (not args.events or args.seconds<12.):
        parser.error('A fixed capture replay duration requires events and at least 12 seconds')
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
    folder = args.output
    folder.mkdir(parents=True)
    if shutil.disk_usage(folder).free<30*1024**3:
        raise RuntimeError('Disk limit')
    baseline = read(Path('quality_reports/26-12-27-net_stage78_generalization/response/control.json'))
    args.control = {key:baseline[key] for key in ('response_gain','response_weights')}
    args.control['phase_gain'] = args.phase_gain
    args.control['align'] = args.align
    args.control['rebound'] = args.rebound
    args.control['settle_gain'] = args.damping
    args.control['drop_limit'] = args.unload
    if args.impact:
        args.control['impact'] = read(args.impact)[0]['impact']
        args.impact = str(args.impact)
    if args.yield_profile:
        args.control['yield_profile'] = read(args.yield_profile)[0]['impact']
        args.yield_profile = str(args.yield_profile)
    write(folder/'config.json',dict(vars(args),output=str(folder),events=str(args.events or ''),through=str(args.through or ''),route='autonomous'))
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
    if args.through:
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
