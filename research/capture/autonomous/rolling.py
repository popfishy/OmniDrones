"""Online visibility-limited MINCO legs, each ending at rest inside measured space."""

from time import perf_counter

import numpy as np

from omni_drones.planning.net_minco import Solver
from research.capture.stage7.reference import curve,DT,smooth
from research.capture.stage8.plans import BINARY
from .lidar import LocalMap,pixel,search
from .splice import rotated,compensated_drive


def norm(values):
    return np.linalg.norm(values,axis=-1)


def at(field,points):
    return field[tuple(pixel(points).T)]


def segment(solver,state,end,pace,rapid=False):
    delta = end-state[0,:2]
    distance = norm(delta)
    direction = delta/max(.001,distance)
    along = state[1,:2]@direction
    ramp = min(1.9,np.sqrt(distance*2.3))
    if rapid:
        ramp = min(max(1.38,pace*.82),np.sqrt(distance*1.45))
    speed = min(pace,distance/ramp)
    rise = max(.7,ramp*(1.-np.clip(along/speed,0.,.7)))
    cruise = (distance-.5*(along+speed)*rise-.5*speed*ramp)/speed
    if cruise>.75:
        times = np.cumsum([0.,rise,cruise,ramp])
        knots = np.zeros((4,3,15))
        knots[1,0,:2] = state[0,:2]+.5*(along+speed)*rise*direction
        knots[2,0,:2] = end-.5*speed*ramp*direction
        knots[1:3,1,:2] = speed*direction
    else:
        duration = max(1.4,rise+cruise+ramp)
        times = np.linspace(0.,duration,3)
        knots = np.zeros((3,3,15))
        knots[1,0,:2] = state[0,:2]+delta*.5+state[1,:2]*duration*.15
        knots[1,1,:2] = delta*1.88/duration-.44*state[1,:2]
        knots[1,2,:2] = -1.5*state[1,:2]/duration
    knots[0,:,:2] = state[:,:2]
    knots[-1,0,:2] = end
    clock = np.arange(0.,times[-1]+DT,DT)
    return curve(solver,times,knots,clock)[:,:,:3]


class Navigator:
    interval = 62
    lead = 64
    def __init__(self,solver,start,yaw,goal,ticks,entry,adaptive):
        self.solver,self.goal,self.entry = solver,np.array(goal),entry
        self.start,self.adaptive = np.array(start),adaptive
        self.world = LocalMap()
        self.path = np.zeros((ticks+1,3,3))
        self.path[:,0] = start
        self.heading = np.full(ticks+1,float(yaw))
        self.span = np.full((ticks+1,2),1.25)
        self.initial = rotated(self.heading[:1],self.span[:1])[0]
        self.stop = entry
        self.events = []
        self.status = 'observe'
        self.arrival = None
        self.last_resize = entry
        self.last_scan = None
        self.detour = False
        self.bridge = False

    def ingest(self,packet):
        self.last_scan = packet.time
        self.world.update(packet)

    def choose(self,tick,safe,guide,mass,offset):
        state = self.path[tick].copy()
        start = state[0,:2]
        yaw = self.heading[tick]
        aligned = round(yaw/(np.pi/2))*np.pi/2
        if abs(yaw-aligned)>.001 or tick<self.last_resize and self.status=='align':
            if tick>=self.last_resize:
                count = max(180,int(abs(yaw-aligned)*1.875/(.45*DT))+1)
                if tick+count>=len(self.path):
                    return 'timeout',None
                if safe[tuple(pixel(start))]<1.4:
                    return 'rotation_blocked',None
                self.heading[tick:] = yaw+(aligned-yaw)*smooth(np.arange(len(self.heading)-tick)/count)
                self.last_resize = tick+count
                return 'align',tick+count
            return 'align',None
        goal = self.goal[:2]
        done = norm(start-goal)<.025 and norm(state[1])<.04
        if done:
            route = start[None]
        else:
            route = search(guide,safe,start,goal,self.adaptive)
            if not len(route) and self.detour:
                route = search(guide,safe,start,goal,self.adaptive,expanded=True)
            if not len(route):
                return 'blocked',None
        distance = np.r_[0.,norm(np.diff(route,axis=0)).cumsum()]
        tight = at(guide,route[distance<(2. if self.bridge else 6.5)]).min()<1.04
        size = self.span[tick,0]
        desired = .95 if tight and self.adaptive else 1.25
        if tick>=self.last_resize and abs(size-desired)>.001 and tick+410<len(self.span):
            clear = at(safe,self.path[tick:max(tick+1,self.stop+1),0,:2]).min()
            if desired<size or clear>=1.06:
                count = int(1.875*abs(size-desired)/(.19*DT))+1
                self.span[tick:] = size+(desired-size)*smooth(np.arange(len(self.span)-tick)/count)[:,None]
                self.last_resize = tick+count
                return ('contract' if tight else 'expand'),max(self.stop,self.last_resize)
        if done:
            if tick>=self.last_resize and size>1.24:
                self.arrival = tick
            return 'hold',None
        if norm(self.path[self.stop,0,:2]-goal)<.01:
            return 'settle',None
        pace = np.clip(1.85-1.4*abs(mass-.18)-norm(offset),1.45,1.85)
        if min(size,desired)<1.24:
            pace = min(pace,1.3)
        limit = .84 if self.adaptive else .93
        unseen = np.flatnonzero(at(safe,route)<=limit+.015)
        last = min(unseen[0]-1 if len(unseen) else len(route)-1,np.searchsorted(distance,2.45 if self.bridge else 7.))
        if last<=0:
            return 'occluded',None
        far = np.unique(np.r_[np.arange(last,0,-3),np.arange(1,min(last,8)+1)])[::-1]
        sample = start+(route[far,None]-start)*np.linspace(0.,1.,180)[None,:,None]
        candidates = far[(at(safe,sample.reshape(-1,2)).reshape(len(far),-1)>limit+.015).all(1)]
        for index in candidates:
            remaining = norm(route[index]-start)
            if remaining<.001 or remaining<.07 and norm(route[index]-goal)>.001:
                continue
            trial = segment(self.solver,state,route[index],pace)
            end = tick+len(trial)-1
            if end+125>=len(self.path):
                continue
            if norm(trial[:,2]).max()>1.85 or norm(trial[:,1]).max()>2.05 or norm(np.diff(trial[:,2],axis=0)).max()>DT*9.:
                continue
            half = .93-.30*(1.25-self.span[tick:end+1,0])
            if (at(safe,trial[:,0,:2])<=half+.015).any():
                continue
            if self.stop>tick and norm(self.path[self.stop,0,:2]-start)>=norm(route[index]-start)-.15 and norm(route[index]-goal)>.001:
                return 'commit',None
            trial[:,0,2] = self.start[2]
            self.path[tick:end+1] = trial
            self.path[end+1:] = trial[-1]
            self.stop = end
            return 'advance',max(end,self.last_resize)
        return 'brake',None

    def update(self,tick,mass,offset):
        started = perf_counter()
        guide,safe = self.world.clearances()
        switch = tick+self.lead
        status,end = self.choose(switch,safe,guide,mass,offset)
        self.status = status
        section = None
        if end is not None:
            first = max(self.entry,switch-100)
            last = min(len(self.path),end+126)
            path = self.path[first:last].copy()
            path[:,0] -= self.start
            arms = rotated(self.heading[first:last],self.span[first:last])
            carriers = np.repeat(path[:,0,None],4,axis=1)
            carriers[:,:,:2] += arms-self.initial
            drive = compensated_drive(path,carriers)
            force = np.repeat(.15*(path[:,2,None]+[0.,0.,9.81]),4,axis=1)
            force[:,:,2] += (mass*9.81*(arms@offset)).clip(-.15,.15)
            section = switch,drive[switch-first:],force[switch-first:]
        self.events.append(dict(tick=tick,switch=switch,scan=self.last_scan,mode=status,stop=self.stop,
                                span_end=self.span[-1].tolist(),yaw_end=float(self.heading[-1]),
                                risk=float(getattr(self,'risk',0.)),
                                anchor=self.path[switch,0].tolist(),endpoint=self.path[self.stop,0].tolist(),
                                span=float(self.span[switch,0]),speed=float(norm(self.path[switch,1])),
                                mass=mass,hits=int(self.world.hits.sum()),ms=1000.*(perf_counter()-started)))
        return section
