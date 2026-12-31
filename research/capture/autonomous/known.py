"""Full-map MINCO transport from the measured pickup exit to the assigned goal."""

from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d,map_coordinates,minimum_filter1d
from scipy.sparse import bmat,diags
from scipy.sparse.csgraph import dijkstra

from omni_drones.planning.net_search import ConfigurationSearch,gap_grid,grid_graph
from research.capture.stage7.reference import DT,smooth
from .forest import MARGIN
from .splice import clearance,compensated_drive,rotated
from .transport import norm,shape_path,timed_reference
from .woodland import FlightLog


BOUNDS = (20.,29.)


class Flight(FlightLog):
    def __init__(self,args,cases,plans,queue=None):
        self.folder,self.plans = args.output,plans
        self.queue = queue
        self.weighing = {slot for slot,plan in enumerate(plans) if getattr(args,'replan_loaded',False) and plan.get('joint')}
        self.positions,self.pilots = [],[]
        for case,result in zip(cases,plans):
            count = result['horizon']+1
            events = []
            if 'forest_stats' in result:
                events.append(dict(mode='global',tick=0,preflight_ms=result['forest_stats']['elapsed_ms']))
                compact = np.flatnonzero(result['forest_spans'].min(1)<1.249)
                if len(compact):
                    events.append(dict(mode='contract',tick=int(compact[0])))
            self.pilots.append(SimpleNamespace(goal=np.asarray(case['goal']),events=events,
                entry=result['forest_entry'],arrival=result.get('arrival_tick'),status='global' if events else 'rejected',
                span=result.get('forest_spans',np.full((count,2),1.25)),
                heading=result.get('forest_heading',np.full(count,result['forest_yaw']))))

    def step(self,tick,env,observer,path,drive,heading,prior,camera):
        self.positions.append(env.drone.get_state()[...,:3].clone())
        if self.queue:
            for slot in tuple(self.weighing):
                pilot = self.pilots[slot]
                if tick<pilot.entry+50:
                    continue
                if tick>pilot.entry+125 or any(event['slot']==slot for event in self.queue.events):
                    self.weighing.remove(slot)
                    continue
                if (observer.age_ticks[slot]>180 and observer.handover[slot]>=1. and not observer.lost[slot]
                        and not observer.outage and not env.fail[slot].any()):
                    self.weighing.remove(slot)
                    self.queue.schedule.setdefault(tick,[]).insert(0,dict(slot=slot,goal=pilot.goal.tolist(),mode='weighed'))
            for request in self.queue.schedule.get(tick,()):
                slot = request.get('slot',0)
                ref = self.queue.refs[slot]
                section = slice(tick,len(ref[0]))
                ref[0][section] = self.plans[slot]['reference'][section]
                ref[1][section] = drive[section,slot].cpu().numpy()
                ref[1][section,0] -= self.queue.bias[slot]
                ref[4][section] = prior[section,slot].cpu().numpy()
            self.queue.step(tick,env,observer,path,drive,heading,prior,camera)
            for event in self.queue.events:
                if event['status']!='switched' or event['switch']!=tick:
                    continue
                pilot = self.pilots[event['slot']]
                pilot.goal = np.asarray(event['goal'])
                pilot.arrival = event['end']
                pilot.status = 'redirected'
                pilot.events.append(dict(mode='weighed' if event.get('mode')=='weighed' else 'advance',
                                         tick=event['tick'],switch=tick,speed=event['actual_speed'],
                                         anchor=event['position'],endpoint=event['goal'],ms=event['wall_s']*1000.))
        if camera:
            pilot = self.pilots[0]
            camera.destination = path.new_tensor(pilot.goal)+env.envs_positions[0]
            if not self.queue or not self.queue.events:
                camera.event_status = f'Known map | {pilot.status} | span cmd {pilot.span[tick,0]:.2f} m'

    def score(self,slot,row,data):
        super().score(slot,row,data)
        if self.queue:
            events = [event for event in self.queue.events if event['slot']==slot]
            switched = [event for event in events if event['status']=='switched']
            for event in switched:
                begin = event['switch']-1
                speeds = norm(data[begin:begin+500,3:6])
                if len(speeds)==500:
                    event['minimum_speed_4s'] = float(speeds.min())
                if event.get('exit_prefix'):
                    begin += event['exit_prefix']
                    event['divergence_speed'] = float(norm(data[begin-1,3:6]))
                    if begin+500<=len(data):
                        event['divergence_minimum_4s'] = float(norm(data[begin:begin+500,3:6]).min())
            changes = [event for event in events if event.get('mode')!='weighed']
            count = sum(event['status']=='switched' for event in changes)
            valid = count>0 and all(event['status'] in ('switched','superseded') for event in changes)
            row.update(target_updates=count,redirect_pass=int(row['passed'] and valid),
                       mass_updates=len(switched)-count)

    def close(self):
        if self.queue:
            self.queue.close()
        super().close()


def profile(path,poses,field,yaw):
    gap = map_coordinates(field,((path[:,0,:2]+BOUNDS)/.125).T,order=1,cval=-1.)
    limit = minimum_filter1d(gap,2*round(.7/DT)+1,mode='nearest')
    compact = smooth((.24-limit)/.13)
    spans = 1.25+compact[:,None]*(np.minimum(poses[:,1:],1.035)-1.25)
    spans[limit<.135] = .95
    tight = np.flatnonzero(limit<.135)
    for start,end in zip(tight[:-1],tight[1:]):
        if 1<end-start<round(3.2/DT):
            spans[start:end] = .95
    for values in (spans,spans[::-1]):
        clock = np.arange(len(values))[:,None]*.19*DT
        values[:] = np.minimum.accumulate(values-clock,axis=0)+clock
    spans = gaussian_filter1d(spans,.18/DT,axis=0,mode='nearest')
    heading = yaw+gaussian_filter1d(poses[:,0]*(1.-compact),.28/DT,mode='nearest')
    return heading,spans


def formation_route(columns,start,goal,configuration=False,fixed=False):
    step = .05 if configuration and np.count_nonzero(np.abs(np.asarray(columns)[:,4])>.17)>80 else .1
    fields = [gap_grid(columns,BOUNDS,step,0.,np.full(2,half))-.02 for half in (.93,.84)]
    shape = fields[0].shape
    cells = np.rint(np.asarray([start,goal])/step).astype(int)+np.array(shape)//2
    if (cells<0).any() or (cells>=shape).any() or (fields[0][tuple(cells.T)]<=0.).any():
        raise ValueError('invalid_endpoint')
    if configuration and not fixed:
        from .joint import local_layers
        fields[1],label,profiles = local_layers(columns,fields,step)
    wide,compact = [grid_graph(field,step,.075) for field in fields]
    resize = diags(.5*(fields[0].ravel()>0.))
    graph = wide if fixed else bmat([[wide,resize],[resize,compact*1.08]],format='csr')
    source,target = np.ravel_multi_index(cells.T,shape)
    distance,parents = dijkstra(graph,directed=False,indices=source,return_predecessors=True)
    if not np.isfinite(distance[target]):
        raise ValueError('no_path')
    states = [target]
    while states[-1]!=source:
        states.append(parents[states[-1]])
    states = np.asarray(states[::-1])
    indices = states%fields[0].size
    points = np.array(np.unravel_index(indices,shape)).T
    route = (points-np.array(shape)//2)*step
    keep = np.r_[True,np.diff(indices)!=0]
    if configuration:
        poses = np.tile([0.,1.25,1.25],(len(route),1))
        if not fixed:
            compact = states>=fields[0].size
            poses[compact] = profiles[label.ravel()[indices[compact]]]
        route = np.column_stack((route,poses))
    route = route[keep]
    route[[0,-1],:2] = start,goal
    return route


def global_leg(columns,start,goal,yaw,pace):
    route = formation_route(columns,start,goal)
    field = gap_grid(columns,BOUNDS,.125,0.,np.full(2,.84))
    check = ConfigurationSearch(columns,[[1.52,1.52]],MARGIN,BOUNDS)
    reason = 'clearance'
    for refine in (False,True):
        fine = gap_grid(columns,BOUNDS,.05,0.,np.full(2,.84)) if refine else field
        points = shape_path(route,fine,.05 if refine else .125,refine)
        gap = map_coordinates(field,((points+BOUNDS)/.125).T,order=1,cval=-1.)
        limits = np.clip(2.05+3.*gap,1.,pace)
        path,bias,poses = timed_reference(points,limits,pace,(.84,0.,field,.95),.16,pace=(1.8,2.,2.05))
        ticks = np.arange(-80,len(path)+80).clip(0,len(path)-1)
        path = gaussian_filter1d(path[ticks],.16/DT,axis=0,mode='nearest')
        poses,bias = poses[ticks],bias[ticks]
        heading,spans = profile(path,poses,field,yaw)
        margin = clearance(check,path[:,0,:2],heading,spans)
        if not np.isfinite(margin) or margin<=0.:
            continue
        if norm(path[:,2]).max()>2.55 or norm(np.diff(path[:,2],axis=0)).max()>16.*DT:
            reason = 'dynamics'
            continue
        return path,bias,heading,spans,margin
    raise ValueError(reason)


def join(plan,columns,goal,pace,backend='legacy',morph=False):
    if backend!='legacy':
        from .joint import join_joint
        return join_joint(plan,columns,goal,pace,backend=='fixed',morph)
    started = perf_counter()
    base = plan['reference']
    start = base[-1,0]
    entry = plan['forest_entry']
    initial = plan['forest_yaw']
    aligned = round(initial/(np.pi/2))*np.pi/2
    travel,bias,angles,sizes,margin = global_leg(columns,start[:2],goal[:2],aligned,pace)
    begin = entry+16
    count = len(travel)+375
    end = begin+count
    if end>len(base):
        raise ValueError('horizon')
    clock = np.arange(count)*DT
    index = np.arange(count).clip(max=len(travel)-1)
    path = travel[index].copy()
    path[:,0,:2] -= start[:2]
    phase = smooth(clock/max(1.95,1.875*abs(aligned-initial)/.49))
    heading = initial+(angles[index]-initial)*phase
    delay = min(2.,max(0.,np.argmin(sizes[:,0])*DT-1.75))
    spans = np.maximum(sizes[index],1.25-np.maximum(clock[:,None]-delay,0.)*.19)
    spans = gaussian_filter1d(spans,.12/DT,axis=0,mode='nearest')
    arms = rotated(heading,spans)
    carriers = np.repeat(path[:,0,None],4,axis=1)
    carriers[:,:,:2] += arms-arms[0]
    drive = compensated_drive(path,carriers)
    drive *= smooth(clock[:,None,None,None]/.8)
    path += base[begin:end]
    drive += plan['command'][begin:end]
    weight = smooth(clock/.18)*smooth((3.3-clock)/.5)
    filtered = gaussian_filter1d(drive[:,2],.15/DT,axis=0,mode='nearest')
    drive[:,2] += weight[:,None,None]*(filtered-drive[:,2])
    force = np.repeat(.15*(path[:,2,None]+[0.,0.,9.81]),4,axis=1)
    force += bias[index]-bias[index].mean(1,keepdims=True)
    check = ConfigurationSearch(columns,[[1.52,1.52]],MARGIN,BOUNDS)
    if not all(np.isfinite(values).all() for values in (path,drive,heading,spans,force)):
        raise ValueError('invalid')
    margin = min(margin,clearance(check,path[:,0,:2],heading,spans))
    if margin<=0. or norm(path[-1,0]-goal)>.025:
        raise ValueError('unsafe_join')
    if abs(np.diff(spans,axis=0)).max()>.20001*DT or abs(np.diff(heading)).max()>.60*DT:
        raise ValueError('formation_rate')
    if norm(drive[:,2]).max()>6. or norm(path[:,2]).max()>4.5:
        raise ValueError('bridge_acceleration')
    if norm(force).max()*7/6>2.5 or norm(np.diff(force,axis=0)).max()*7/6>18.*DT:
        raise ValueError('allocation')
    active = np.arange(len(base)-begin).clip(max=count-1)
    base[begin:] = path[active]
    plan['command'][begin:] = drive[active]
    plan['force'][begin:] = force[active]
    plan.update(forest_margin=float(margin),forest_check=check,forest_bridge=begin,arrival_tick=begin+len(travel)-1,
                forest_heading=np.r_[np.full(begin,initial),heading[active]],
                forest_spans=np.vstack((np.full((begin,2),1.25),spans[active])))
    return dict(elapsed_ms=1000.*(perf_counter()-started),margin=float(margin),
                peak=float(norm(travel[:,1]).max()),duration_s=len(travel)*DT,
                span_min=float(spans.min()),span_rate=float(abs(np.diff(spans,axis=0)).max()/DT))
