"""Open approach and an obstacle-checked non-stop transition into a random forest."""

import numpy as np
from scipy.ndimage import label

from omni_drones.planning.net_search import ConfigurationSearch,gap_grid
from research.capture.stage7.reference import DT,derivatives,smooth
from research.capture.stage8.scenarios import draw
from research.common.runtime import read
from .forest import BOUNDS,MARGIN
from .transport import make_reference,norm
from .splice import rotated,clearance,compensated_drive
from .online import Dispatcher


OFFSET = np.array([0.,12.,0.])


def layout(source,identifier,index):
    case = draw(identifier,index+9,'wide')
    scene = read(source)
    trees = np.array(scene['columns'])
    field = gap_grid(trees,BOUNDS,.125,0.,np.zeros(2))
    regions,_ = label(field>1.035)
    random = np.random.default_rng(identifier+281900)
    east = random.uniform(-10.,10.)
    target = np.array([east,random.uniform(-14.,-12.5),random.uniform(2.9,3.5)])
    start = target+[random.uniform(-3.,3.),-random.uniform(9.5,12.5),0.]
    start[2] = random.uniform(2.3,2.85)
    candidates = []
    for column in range(16,305,2):
        group = regions[column,16]
        if not group:
            continue
        portal = np.array([column/8.-20.,-8.])
        delta = trees[:,:2]-portal
        delta[:,1] = np.maximum(0.,delta[:,1])
        if (norm(delta)<1.43+norm(trees[:,2:4])).any():
            continue
        for goal in (scene['start'],scene['goal']):
            if goal[1]<1. or norm(portal-goal)<12.:
                continue
            if regions[tuple(((goal+BOUNDS)*8).astype(int))]==group:
                candidates.append((portal,goal))
    if not candidates:
        raise ValueError('No connected entry')
    goal = next(point for point in (scene['goal'],scene['start']) if any(item[1]==point for item in candidates))
    portals = [entry.tolist() for entry,point in candidates if point==goal]
    scene.update(portals=portals,goal=goal)
    return dict(case,start=start.tolist(),center=target.tolist(),goal=[goal[0],goal[1]+12.,3.2]),scene


def entrance(scene,request):
    target = request['target']
    direction = target-request['start']
    exit_east = target[0]+10.8*direction[0]/norm(direction[:2])
    scene['start'] = min(scene['portals'],key=lambda portal:abs(portal[0]-exit_east)+.12*norm(np.array(portal)-scene['goal']))
    return np.array([scene['start'][0],-.6,3.2])


def join(result,request,scene,pace=None):
    yaw = request['yaw']
    angle = yaw+(result['angle']-yaw+np.pi/4)%(np.pi/2)-np.pi/4
    local = dict(scene,yaw=angle)
    try:
        ref,stats = make_reference(local,pace or 1.65,shaping=.2,joint=True)
    except ValueError:
        if not pace or pace<=1.65:
            raise
        ref,stats = make_reference(local,1.65,shaping=.2,joint=True)
    first = np.flatnonzero(ref[2])[0]+60
    length = 4.6
    ramp = 2.4
    speed = length/ramp
    ticks = np.arange(round(2*ramp/DT)+1)
    bridge = np.zeros((len(ticks),3,3))
    velocity = speed*smooth(ticks*DT/ramp)*smooth(2.-ticks*DT/ramp)
    bridge[:,:,1] = derivatives(np.r_[0.,np.cumsum((velocity[1:]+velocity[:-1])*.5)*DT])
    offset = len(bridge)-210
    if pace:
        for overlap in (210,325,300,270,240):
            candidate = ref[0][first:first+overlap]+bridge[-overlap:]
            if norm(candidate[:,1]).min()>=.65 and norm(candidate[:,2]).max()<=2.55:
                offset = len(bridge)-overlap
                break
    stats['overlap_s'] = (len(bridge)-offset)*DT
    clock = np.arange(offset+len(ref[0])-first+375)
    indices = (clock-offset+first).clip(first,len(ref[0])-1)
    extension = ref[0][indices].copy()+bridge[clock.clip(max=len(bridge)-1)]
    end = result['horizon']-375
    begin = max(result['entry'],end-245)
    horizon = begin+len(clock)-1
    whole = np.arange(horizon+1)
    active = (whole-begin).clip(0,len(clock)-1)
    for key in ('command','reference','normal','empty','feed','braking'):
        result[key] = result[key][whole.clip(max=result['horizon'])]
    path = result['reference']
    path += extension[active]
    heading = ref[3][indices].copy()
    spans = ref[5][indices].copy()
    alignment = smooth(clock/max(351,offset-40))
    heading = angle+(heading-angle)*alignment
    spans = 1.25+(spans-1.25)*alignment[:,None]
    arms = rotated(heading,spans)
    position = np.repeat(extension[:,0,None],4,axis=1)
    position[:,:,:2] += arms-arms[0]
    if pace:
        drive = compensated_drive(extension,position)
        drive *= smooth(clock[:,None,None,None]/100.)
        if norm(drive[:,2]+result['command'][begin:,2]).max()>6.:
            raise ValueError('Unsafe bridge command')
    else:
        position[:,:,:2] += .12*extension[:,2,None,:2]
        drive = derivatives(position)
        drive[:,2,:,:2] += .8*extension[:,2,None,:2]-.2*drive[:,1,:,:2]
    result['command'][begin:] += drive
    result['force'] = np.repeat(.15*(path[:,2,None]+[0.,0.,9.81]),4,axis=1)
    result['force'][begin:] += ref[4][indices]-ref[4][indices].mean(1,keepdims=True)
    trees = np.asarray(scene['columns'])
    trees[:,:2] += OFFSET[:2]
    check = ConfigurationSearch(trees,[[1.52,1.52]],MARGIN,[20.,29.])
    margin = clearance(check,path[begin:,0,:2],heading,spans)
    if margin<=0. or (path[:begin,0,1]>.55).any() or (result['empty'][:,0,:,1]+request['start'][1]>1.).any():
        raise ValueError('Unsafe ingress')
    if abs(np.diff(spans,axis=0)).max()>.20001*DT or norm(result['force']).max()*7/6>2.5:
        raise ValueError('Unsafe formation')
    entry = begin+len(bridge)-1
    result['turns']['corridor'] = path[entry::25,0].copy()
    result['turns']['join'] = entry
    result.update(horizon=horizon,forest_entry=entry,forest_margin=float(margin),forest_bridge=begin,
                  forest_heading=heading[active],forest_spans=spans[active],forest_stats=stats)
    return result


def extend_mission(result,horizon):
    if result['horizon']>horizon:
        raise ValueError('Insufficient recording time')
    indices = np.arange(horizon+1).clip(max=result['horizon'])
    for key in ('reference','command','force','normal','empty','feed','braking','forest_heading','forest_spans'):
        result[key] = result[key][indices]
    result['horizon'] = horizon


class ForestDispatch(Dispatcher):
    def publish(self,slot,tick,path,drive,prior):
        result = self.plans[slot]
        ref = self.refs[slot]
        result['reference'][tick:] = ref[0][tick:]
        result['reference'][tick:,0] += self.offset
        result['command'][tick:] = ref[1][tick:]
        result['command'][tick:,0] += self.bias[slot]
        result['force'][tick:] = ref[4][tick:]
        if result.get('joint'):
            result['forest_heading'][tick:] = ref[3][tick:]
            result['forest_spans'][tick:] = ref[5][tick:]
        result['turns']['corridor'] = result['reference'][result['forest_entry']::25,0].copy()
        for tensor,key in ((path,'reference'),(drive,'command'),(prior,'force')):
            indices = np.arange(tick,len(tensor)).clip(max=result['horizon'])
            tensor[tick:,slot] = tensor.new_tensor(result[key][indices])


def review_events(plans,layouts):
    for slot,(plan,scene) in enumerate(zip(plans,layouts)):
        mode = 'change' if slot<9 else 'continue' if slot<12 else 'reject'
        if 'forest_entry' not in plan:
            yield dict(slot=slot,mode=mode,goal='home',time=0.)
            continue
        tick = plan['arrival_tick']+50 if mode=='continue' else plan['forest_entry']+500
        if mode=='reject':
            tree = scene['columns'][0]
            yield dict(slot=slot,mode=mode,goal=[tree[0],tree[1]+12.,3.2],time=tick*DT)
            yield dict(slot=slot,mode=mode,goal=[24.,13.,3.2],time=(tick+20)*DT)
            tick += 50
        point = np.array([*scene['start'],3.2])+OFFSET
        if mode in ('continue','change'):
            from .events import alternative,districts
            case = dict(id=scene['seed'],start=scene['start'],goal=scene['goal'])
            if mode=='continue':
                point = next(districts(case,scene['columns'],1))+OFFSET
            else:
                point = alternative(case,scene['columns'],plan['reference'][tick,0]-OFFSET)+OFFSET
        yield dict(slot=slot,mode=mode,goal=point.tolist(),time=tick*DT)


def retarget(args,env,plans,layouts,requests,offset=OFFSET,bounds=BOUNDS):
    from types import SimpleNamespace
    cases,refs,bias = [],[],[]
    for result,request in zip(plans,requests):
        path = result['reference'].copy()
        path[:,0] -= offset
        heading = result.get('forest_heading',np.zeros(len(path)))
        spans = result.get('forest_spans',np.full((len(path),2),1.25))
        yaw = request['yaw']
        relative = rotated(heading[-1:],spans[-1:])-rotated(np.array([yaw]),np.full((1,2),1.25))
        shift = result['command'][-1,0]-path[-1,0]
        shift[:,:2] -= relative[0]
        bias.append(shift)
        drive = result['command'].copy()
        drive[:,0] -= shift
        refs.append((path,drive,norm(path[:,1])>.01,heading,result['force'].copy(),spans))
        cases.append(dict(start=[0.,0.,0.],yaw=yaw,goal=path[-1,0].tolist()))
    settings = SimpleNamespace(output=args.output,interactive=False,events=None,workers=3)
    queue = ForestDispatch(settings,cases,refs,[scene['columns'] for scene in layouts],bounds)
    queue.offset = offset
    queue.capture,queue.bias,queue.plans = True,bias,plans
    queue.home = [[*scene['start'],3.2] for scene in layouts]
    if args.redirect_review:
        from research.common.runtime import write
        events = list(review_events(plans,layouts))
        write(args.output/'assigned.json',events)
    else:
        events = read(args.events) if args.events else []
    for event in events:
        slot = event.get('slot',0)
        if 'forest_entry' not in plans[slot] or plans[slot]['turns'].get('rejected'):
            queue.events.append(dict(slot=slot,id=len(queue.events),status='withheld',target=event['goal'],mode=event.get('mode','script')))
            continue
        tick = max(round(event['time']/DT),plans[slot]['forest_entry']+1)
        if tick>plans[slot]['horizon']:
            raise ValueError('Event outside mission horizon')
        goal = event['goal']
        if not isinstance(goal,str):
            goal = (np.array(goal)-offset).tolist()
        queue.schedule.setdefault(tick,[]).append(dict(event,goal=goal))
    return queue
