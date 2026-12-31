"""Identical simulator inputs for global and sensor-only navigation."""

import numpy as np

from research.capture.stage8.scenarios import draw
from research.transport.payload_cases import draw_payload
from research.common.runtime import read,write
from research.capture.stage7.reference import DT
from .transport import norm


class FlightLog:
    def score(self,slot,row,data):
        pilot = self.pilots[slot]
        if not self.plans:
            row['passed'] &= row['functional']
            row['strict'] &= row['functional']
        else:
            terminal = data[-314:]
            entry = pilot.entry
            row['join_speed'] = float(norm(data[entry-1,3:6])) if entry<len(data) else None
            row['join_min_4s'] = float(norm(data[entry-1:entry+499,3:6]).min()) if entry+499<=len(data) else None
            delta = norm(terminal[:,6:9]+[0.,0.,.187]-pilot.goal)
            reached = len(terminal)==314 and delta[:64].max()<=.30 and delta[64:].max()<=.45
            if not reached:
                row.update(arrived=0,completed=0,actual=0,passed=0)
        if not row['passed'] and not row['reason']:
            row['reason'] = 'goal'
        events = pilot.events
        elapsed = [event['ms'] for event in events if 'ms' in event]
        payload = data[-1,6:9] if self.plans else data[-1,23:26]
        row.update(planner_p95=float(np.percentile(elapsed,95)) if elapsed else None,
                   advances=sum(event['mode']=='advance' for event in events),last_mode=pilot.status,
                   moving_updates=sum(event['mode']=='advance' and event['speed']>.5 for event in events),
                   goal_error=float(norm(payload+[0.,0.,.187]-pilot.goal)),
                   span_min=float(pilot.span.min()),span_rate=float(abs(np.diff(pilot.span,axis=0)).max()/DT),
                   reference_arrival=pilot.arrival*DT if pilot.arrival else None)

    def close(self):
        import torch
        write(self.folder/'decisions.json',[pilot.events for pilot in self.pilots])
        if self.positions:
            sensor = {}
            if hasattr(self.pilots[0],'world'):
                sensor = dict(hits=np.stack([pilot.world.hits for pilot in self.pilots]),
                              free=np.stack([pilot.world.free for pilot in self.pilots]))
            positions = torch.stack(self.positions).cpu().numpy()
            first,second = np.triu_indices(4,1)
            np.savez_compressed(self.folder/'formation.npz',positions=positions,
                                separation=norm(positions[:,:,first]-positions[:,:,second]),
                                span=np.stack([pilot.span for pilot in self.pilots]),
                                heading=np.stack([pilot.heading for pilot in self.pilots]),**sensor)


def worlds(args,capture):
    cases,forests,passages = [],[],[]
    screened = read(args.dense_scenes) if args.terrain=='dense' else None
    for index in range(args.index,args.index+args.count):
        kind = args.terrain
        seed = args.base+index
        if kind=='regression':
            kind = 'natural' if index<12 else 'narrow'
            seed = args.base+10000*(index//12)+index%12
            index %= 12
        if kind=='morph-probe':
            from .morph import PROBE_SIZES
            diameter,mass = PROBE_SIZES[index]
            case,_ = sample(seed,index,'natural',capture)
            case.update(terrain=kind,shape='sphere',dimensions=[diameter]*3,mass_kg=mass,rpy=[0.]*3,
                        goal=[0.,-.6,3.2])
            columns,passage = np.array([[18.,22.,.10,0.,0.]]),None
        elif screened is not None:
            item = screened[index]
            case,columns,passage = dict(item['case']),np.asarray(item['trees']),None
        else:
            case,(columns,passage) = sample(seed,index,kind,capture)
        case.update(duration=args.seconds,ms=args.ms,policy=args.policy)
        cases.append(case)
        forests.append(columns)
        passages.append(passage)
    write(args.output/'passages.json',passages)
    write(args.output/'maps.json',[columns.tolist() for columns in forests])
    return cases,forests


def terrain(seed,kind,shift):
    random = np.random.default_rng(seed+1760000)
    columns = []
    passage = None
    if kind=='oblique':
        angle = random.choice([-1.,1.])*np.pi/6
        cross = np.array([np.cos(angle),np.sin(angle)])
        along = np.array([-cross[1],cross[0]])
        center = np.array([random.uniform(-1.,1.),0.])
        width = 1.84
        passage = dict(center=(center+[0.,shift]).tolist(),width=width,slope=float(np.tan(angle)))
        for side in (-1.,1.):
            for distance in np.arange(width/2+.14,26.,.39):
                for depth in ([-1.2,-.6,0.,.6,1.2] if distance<1.2 else [0.]):
                    point = center+side*distance*cross+depth*along
                    columns.append([*point,.14,.31,angle])
    elif kind=='slalom':
        sign = random.choice([-1,1])
        origin = random.uniform(-1.,1.)
        gates = []
        for index,north in enumerate((-5.8,0.,5.8)):
            east = round(origin+sign*(-1)**index*random.uniform(1.2,2.),1)
            slope = random.uniform(-.1,.1)
            width = random.uniform(1.83,1.85)
            gates.append(dict(center=[east,north+shift],width=width,slope=slope))
            for side in (-1,1):
                edge = width/2
                while edge<20.-side*east:
                    radius = random.uniform(.12,.18)
                    offset = side*(edge+radius)
                    columns.append([east+offset,north+slope*offset,radius,.14,0.])
                    edge += 2*radius+random.uniform(.4,.88)
        passage = dict(gates[0],gates=gates)
    elif kind!='natural':
        east = random.integers(-36,37)/10.
        north = random.uniform(-2.5,2.5)
        width = random.uniform(1.82,1.85) if kind=='narrow' else random.uniform(1.2,1.48)
        slope = random.uniform(-.12,.12)
        passage = dict(center=[east,north+shift],width=width,slope=slope)
        for sign in (-1,1):
            edge = width/2
            while edge<20.-sign*east:
                radius = random.uniform(.12,.20)
                offset = sign*(edge+radius)
                columns.append([east+offset,north+offset*slope,radius,.16,0.])
                edge += 2*radius+random.uniform(.24,.62)
    for _ in range(135):
        point = random.uniform([-19.6,-9.9],[19.6,9.9])
        if kind=='oblique':
            if abs((point-center)@along)<3.8 or abs(point[0])<4.:
                continue
        elif kind=='slalom':
            if abs(point[0]-origin)<4. and abs(point[1])<8.:
                continue
        elif passage and abs(point[1]-north-(point[0]-east)*slope)<2.85:
            continue
        if columns and np.linalg.norm(point-np.asarray(columns)[:,:2],axis=1).min()<.68:
            continue
        radius = random.uniform(.09,.20)
        depth,angle = (random.uniform(.09,.225),random.uniform(-np.pi,np.pi)) if random.random()<.45 else (0.,0.)
        columns.append([*point,radius,depth,angle])
    columns = np.asarray(columns)
    columns[:,1] += shift
    return columns,passage


def sample(seed,index,kind,capture=False):
    if kind=='slalom' and 12<=index<16:
        index = (13,14,16,17)[index-12]
    group = 9+3*(index%3)+(index//3)%3
    case = draw(seed,group,'wide')
    random = np.random.default_rng(seed+275900)
    shift = 13. if capture else 0.
    goal = [random.uniform(-5.,5.),shift+13.,3.2]
    if capture:
        target = np.array([random.uniform(-5.,5.),random.uniform(-12.,-11.4),random.uniform(2.9,3.5)])
        angle = random.uniform(-.29,.29)
        start = target-random.uniform(9.,15.75)*np.array([np.sin(angle),np.cos(angle),0.])
        start[2] = random.uniform(2.3,2.85)
        case.update(start=start.tolist(),center=target.tolist(),offset=[0.,0.])
    else:
        case.update(draw_payload(seed,group))
        start = [random.uniform(-5.,5.),-13.,3.2]
        distance = float(np.linalg.norm(np.subtract(start,goal)))
        case.update(start=start,baseline=distance,length=distance,open_start=0,open_stop=0,open_length=0.,
                    level=3,method='joint',cushion=1.72,follow_3d=True)
    return dict(case,goal=goal,terrain=kind),terrain(seed,kind,shift)
