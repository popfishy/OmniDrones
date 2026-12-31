"""Latest-valid-goal dispatch shared by scripted replay and Isaac viewport clicks."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from time import perf_counter

import numpy as np

from omni_drones.planning.net_search import ConfigurationSearch
from research.capture.stage7.reference import DT
from research.common.runtime import read,write
from .forest import MARGIN,BOUNDS
from .splice import replan,valid_goal


def warmup():
    return perf_counter()


def solve(requested,*args):
    result,stats = replan(*args)
    return result,dict(stats,wall_s=perf_counter()-requested)


class Dispatcher:
    def __init__(self,args,cases,refs,forests,bounds=BOUNDS):
        self.args,self.cases,self.refs = args,cases,refs
        self.columns = [tuple(map(tuple,trees)) for trees in forests]
        self.checks = [ConfigurationSearch(trees,[[1.52,1.52]],MARGIN,bounds) for trees in forests]
        self.pool = ProcessPoolExecutor(min(args.workers,len(cases)),mp_context=multiprocessing.get_context('spawn'))
        for future in [self.pool.submit(warmup) for _ in range(min(args.workers,len(cases)))]:
            future.result()
        self.events,self.pending,self.schedule = [],{},{}
        self.waiting = {}
        self.panel = None
        self.capture = False
        self.home = [case['start'] for case in cases]
        for request in read(args.events) if args.events else []:
            slot = request.get('slot',0)
            if not 0<=slot<len(refs) or not 0<round(request['time']/DT)<len(refs[slot][0]):
                raise ValueError('Invalid event slot or time')
            self.schedule.setdefault(round(request['time']/DT),[]).append(request)

    def extend(self,env,observer):
        import torch
        from .execute import extend
        self.refs[0] = extend(self.refs[0],len(self.refs[0][0])+7500)
        env.max_episode_length += 7500
        env.clearance_monitor.horizons += 7500*env.substeps
        samples = observer.noise.new_empty(7500,*observer.noise.shape[1:]).normal_()
        observer.noise = torch.cat((observer.noise,samples))

    def request(self,tick,slot,target,observer):
        case,ref = self.cases[slot],self.refs[slot]
        hold = isinstance(target,str) and target=='hold'
        if isinstance(target,str):
            target = {'home':self.home[slot],'hold':case['goal']}[target]
        goal = np.asarray(target,dtype=float)
        event = dict(slot=slot,id=len(self.events),tick=tick,target=goal.tolist(),hold=hold,status='invalid_goal')
        self.events.append(event)
        if not hold and not valid_goal(self.checks[slot],goal):
            return
        if tick<625 or observer.outage or self.capture and not observer.ready[slot]:
            event.update(status='unavailable')
            return
        if slot in self.waiting:
            self.waiting.pop(slot).update(status='superseded')
        if slot in self.pending:
            previous,future = self.pending.pop(slot)
            previous.update(status='superseded')
            future.cancel()
        self.submit(tick,event,observer)

    def submit(self,tick,event,observer):
        slot = event['slot']
        case,ref = self.cases[slot],self.refs[slot]
        joint = self.capture and getattr(self,'plans',None) and self.plans[slot].get('joint') and not event['hold']
        switch = tick+(150 if joint else 75)
        if switch+314>=len(ref[0]):
            event.update(status='horizon')
            return
        if switch-event['tick']>250:
            event.update(status='expired')
            return
        if observer.outage or self.capture and (not observer.ready[slot] or observer.lost[slot]):
            event.update(status='waiting_measurement')
            self.waiting[slot] = event
            return
        goal,hold = np.asarray(event['target']),event['hold']
        origin = np.r_[case['start'],case['yaw']]
        old = tuple(array[switch:switch+750].copy() for array in ref)
        mass = float(observer.mass[slot].clamp(.1,.3))
        offset = observer.offset[slot].cpu().numpy().copy()
        repeated = any(item['slot']==slot and item['status']=='switched' and tick-item['switch']<625 for item in reversed(self.events))
        event.update(status='pending',switch=switch,mass=mass,offset=offset.tolist(),repeated=repeated)
        if joint:
            from .joint import redirect
            self.pending[slot] = event,self.pool.submit(redirect,perf_counter(),self.columns[slot],origin,old,goal,mass,offset,
                                                        self.plans[slot].get('morph',False))
        else:
            self.pending[slot] = event,self.pool.submit(solve,perf_counter(),self.columns[slot],origin,old,goal,mass,offset,
                                                        hold,repeated,self.checks[slot].bounds)

    def step(self,tick,env,observer,path,drive,heading,prior,camera):
        if camera and tick==1 and not self.capture:
            camera.tracks = drive[::8,0,0]+env.formation[0]+env.start[0]+env.envs_positions[0]
        if self.args.interactive:
            if self.panel is None:
                from .viewport import Panel
                self.panel = Panel(env)
            if tick%4==1:
                self.panel.update(env,self.events,path[tick:,0],drive[tick:,0])
                for target in self.panel.consume():
                    self.request(tick,0,target,observer)
        for request in self.schedule.get(tick,[]):
            self.request(tick,request.get('slot',0),request['goal'],observer)
            self.events[-1]['mode'] = request.get('mode','script')
        for slot,event in list(self.waiting.items()):
            del self.waiting[slot]
            self.submit(tick,event,observer)
        for slot,(event,future) in list(self.pending.items()):
            if tick<event['switch']:
                if future.done() and 'received' not in event:
                    event.update(received=tick)
                continue
            del self.pending[slot]
            if not future.done() or tick!=event['switch']:
                future.cancel()
                event.update(status='expired')
                continue
            result,stats = future.result()
            event.update(stats)
            if result is None:
                continue
            if stats['wall_s']>(1.2 if stats.get('kind')=='joint' else 2.):
                event.update(status='expired')
                continue
            ref,case = self.refs[slot],self.cases[slot]
            origin = 0. if self.capture else env.start[slot]
            error = float((observer.center[slot]-origin-path[tick-1,slot,0]).norm())
            rate = float((observer.velocity[slot]-path[tick-1,slot,1]).norm())
            event.update(error=error,rate_error=rate,actual_speed=float(env.net_velocity[slot].norm()))
            if (observer.outage or error>.45 or rate>1.25 or bool(env.fail[slot].any()) or
                    self.capture and not observer.ready[slot]):
                event.update(status='state_guard')
                continue
            if self.capture and observer.lost[slot]:
                event.setdefault('discarded',[]).append(dict(switch=tick,reason='lost_measurement',wall_s=stats['wall_s']))
                event.pop('received',None)
                self.submit(tick,event,observer)
                continue
            duration = len(ref[0])-tick
            if len(result[0])+314>duration:
                event.update(status='horizon')
                continue
            indices = np.arange(duration).clip(max=len(result[0])-1)
            for array,update in zip(ref,result):
                array[tick:] = update[indices]
            if self.capture:
                self.publish(slot,tick,path,drive,prior)
            else:
                for tensor,index in ((path,0),(drive,1),(heading,3),(prior,4)):
                    tensor[tick:tick+duration,slot] = tensor.new_tensor(ref[index][tick:])
                drive[tick:tick+duration,slot,0,:,2] += .09
            event['previous_goal'] = case['goal']
            event['position'] = env.net_center[slot].detach().cpu().tolist()
            case['goal'] = event['goal']
            if camera:
                camera.route = path[tick::8,slot,0]+origin+env.envs_positions[slot]
                if not self.capture:
                    camera.tracks = drive[tick::8,slot,0]+env.formation[slot]+env.start[slot]+env.envs_positions[slot]
            event.update(status='switched',sim_s=(tick-event['tick'])*DT,end=tick+len(result[0])-1)
            print('SWITCH',event,flush=True)
        if camera and self.events:
            last = self.events[-1]
            camera.event_status = f"Goal {last['id']+1}: {last['status']} {last.get('kind','')}"
        if self.events and tick%125==0:
            write(self.args.output/'events.json',self.events)

    def score(self,slot,row,data):
        from .review import distinct_flight
        events = [event for event in self.events if event['slot']==slot]
        switches = [event for event in events if event['status']=='switched']
        valid_sequence = True
        for event in switches:
            if event.get('mode')=='continue':
                from .calibrate import arrival
                prior = arrival(data[:event['tick']-1],dict(goal=event['previous_goal']),[])
                event['prior_arrival'] = prior['functional']
                valid_sequence &= bool(prior['functional'])
        if events and events[0].get('mode')=='reject':
            valid_sequence &= [event['status'] for event in events]==['invalid_goal','invalid_goal','switched']
        row['distinct_flight'] = int(distinct_flight(switches)) if len(events)>=10 else None
        if events and events[0].get('mode')=='long':
            valid_sequence &= len(switches)==10 and bool(row['distinct_flight'])
        for event in switches:
            begin = event['switch']-2
            speeds = data[begin:begin+500,6]
            if len(speeds)==500:
                event['minimum_speed_4s'] = float(speeds.min())
        row.update(updates=len(switches),requests=len(events),nonzero=sum(event['actual_speed']>=.5 for event in switches),
                   over15=sum(event['actual_speed']>=1.5 for event in switches),over30=sum(event['actual_speed']>=3. for event in switches))
        if not valid_sequence or not switches or any(event['status'] not in ('switched','superseded','invalid_goal') for event in events):
            row.update(functional=0)
        row.update(effective=None,baseline_speed=None,speed_pass=None)

    def close(self):
        for event in self.waiting.values():
            event.update(status='unfinished')
        for event,future in self.pending.values():
            event.update(status='unfinished')
            future.cancel()
        self.pool.shutdown(wait=True,cancel_futures=True)
        write(self.args.output/'events.json',self.events)
        if self.panel:
            self.panel.close()
