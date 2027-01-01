"""Position-only dynamic interception."""
from collections import deque
from time import perf_counter

import numpy as np

from research.capture.stage7.reference import DT, smooth
from research.capture.stage8.scenarios import frame


class Tracker:
    def __init__(self, acceleration=False):
        order = 3 if acceleration else 2
        self.state = np.zeros((order,3))
        self.cov = np.eye(order)*1e5
        self.stamp = None

    def observe(self, stamp, position):
        if self.stamp is not None:
            if stamp<=self.stamp:
                return
            self.state,self.cov = self.predict(stamp)
        gain = self.cov[:,0]/(self.cov[0,0]+.01**2)
        self.state += gain[:,None]*(position-self.state[0])
        self.cov -= np.outer(gain,self.cov[0])
        self.stamp = stamp

    def predict(self, when):
        if self.stamp is None or when<self.stamp:
            raise ValueError('Missing or future measurement')
        dt = when-self.stamp
        transition = np.array([[1.,dt,dt**2/2],[0.,1.,dt],[0.,0.,1.]])[:len(self.state),:len(self.state)]
        return transition@self.state, transition@self.cov@transition.T

    def ready(self, now):
        _,cov = self.predict(now)
        return now-self.stamp<.16 and cov[0,0]<.01**2 and cov[1,1]<.015**2


class Sensor:
    def __init__(self, seed):
        self.random = np.random.default_rng(seed+380001)
        self.pending = deque()

    def sample(self, stamp, center):
        if self.random.random()>=.08:
            self.pending.append((stamp+.042,stamp,center+self.random.normal(0.,.01,3)))

    def deliver(self, now, tracker):
        while self.pending and self.pending[0][0]<=now+1e-9:
            _,stamp,position = self.pending.popleft()
            tracker.observe(stamp,position)


def scenario(case,index,descending,ballistic=False):
    random = np.random.default_rng(case['id']+77553)
    angle = np.deg2rad([12.,55.,88.,105.,-32.,-83.][index%6]+random.uniform(-5.,5.))
    speed = random.uniform(.5,1.2 if descending else 1.5)
    descent = random.uniform(.5,.91) if descending else 0.
    velocity = np.array([speed*np.sin(angle),speed*np.cos(angle),-descent])
    center = np.array(case['center'])-10.45*velocity
    if np.linalg.norm(center[:2]-case['start'][:2])<1.6:
        velocity[0] *= -1.
        center = np.array(case['center'])-10.45*velocity
        if np.linalg.norm(center[:2]-case['start'][:2])<1.6:
            velocity[:2] = [speed,0.]
            center = np.array(case['center'])-10.45*velocity
    if ballistic:
        case['az'] = float(random.uniform(-.18,-.13))
        center[2] = random.uniform(5.3,6.4)
        velocity[2] = (case['center'][2]-center[2])/10.45-.5*case['az']*10.45
    case.update(center=center.tolist(),motion=velocity.tolist(),shape='sphere',rpy=[0.]*3,
                dimensions=[float(random.uniform(.30,.32))]*3,mass_kg=[.1,.2,.3][(index+index//3)%3])


def initialize(case):
    sensor = Sensor(case['id'])
    tracker = Tracker('az' in case)
    for stamp in np.arange(-200 if 'az' in case else -100,1)*.02:
        position = np.asarray(case['center'])+stamp*np.asarray(case['motion'])
        position[2] += .5*stamp**2*case.get('az',0.)
        sensor.sample(stamp,position)
    sensor.deliver(0.,tracker)
    return sensor,tracker


def intercept(request, tracker, alternatives=False):
    if not tracker.ready(0.):
        raise ValueError('Unconverged tracker')
    start = request['start']
    choices = []
    speed = 21.6/(544*DT)
    for tick in range(1210,1551,10):
        time = tick*DT
        state,cov = tracker.predict(time)
        target,velocity = state[:2]
        limit = .11 if len(state)==3 else .04
        if not (2.85<target[2]<3.6 and target[1]<-10. and cov[0,0]<limit**2):
            continue
        direct = np.arctan2(*(target-start)[1::-1])
        for angle in direct+np.deg2rad(np.arange(-30,31,5)):
            axis = frame(angle)[0]
            closing = np.linalg.norm(speed*axis-velocity+[0.,0.,.35+.75*velocity[2]])
            exit_point = target+10.8*axis
            if not 3.62<closing<5.45 or exit_point[1]>.3 or abs(exit_point[0])>9.:
                continue
            transfer = np.linalg.norm(target-10.8*axis-[0.,0.,.64]-start)
            duration = max(2.8,1.45*np.sqrt(transfer))
            earliest = duration+3.14+.48-np.clip(1.67-.24*transfer,.55,1.6)+544*DT
            if earliest>time:
                continue
            cost = (closing-4.65)**2+.14*transfer+.12*abs(exit_point[0])+.35*abs(time-10.45)+abs(target[2]-3.2)
            choices.append((cost,time,angle,target,velocity))
    if not choices:
        raise ValueError('Unreachable intercept')
    proposals = []
    for _,time,angle,target,velocity in sorted(choices,key=lambda item:item[0]):
        if any(abs(angle-other['bearing'])<.16 and abs(time-other['meet'])<.45 for other in proposals):
            continue
        proposals.append(dict(request,target=target,meet=time,bearing=angle,drift=velocity,
                              goal=np.array([target[0]+10.8*np.cos(angle),-.6,3.2])))
        if len(tracker.state)==3:
            proposals[-1]['accel'] = float(tracker.state[2,2])
        if not alternatives:
            return proposals[0]
        if len(proposals)>=6:
            break
    return proposals


def hover_ticks(future):
    for tick in range(1,376):
        yield tick
        if future.done():
            return
    raise TimeoutError('Planning exceeded the physical hover prefix')


class Approach:
    def __init__(self, channels):
        self.channels = channels
        self.events = []

    def sample(self,tick,positions):
        for index,position in enumerate(positions):
            elapsed = (tick-1)*8+index*(8//len(positions))
            if elapsed and elapsed%20==0:
                for (sensor,_),center in zip(self.channels,position.cpu().numpy()):
                    sensor.sample(elapsed*.001,center)

    def step(self,tick,observer,plans,command,path,empty,force):
        now = (tick-1)*DT
        for slot,(sensor,tracker) in enumerate(self.channels):
            plan = plans[slot]
            if plan['turns'].get('rejected'):
                continue
            meet = plan['mid']+3.
            if now>meet+.5:
                continue
            sensor.deliver(now,tracker)
            state,_ = tracker.predict(now)
            observer.target[slot] = observer.target.new_tensor(state[0])
            observer.target_vel[slot] = observer.target.new_tensor(state[1])
            observer.target_age[slot] = now-tracker.stamp
            if tick%125 or meet-now<1.75 or not tracker.ready(now):
                continue
            started = perf_counter()
            prediction,cov = tracker.predict(meet)
            relative = plan['speed']*plan['frame'][0]-prediction[1]
            error = prediction[0]-plan['aim']
            adjustment = np.clip(.1*error@relative/(relative@relative),-.001,.001)
            adjusted = meet+adjustment
            aim = tracker.predict(adjusted)[0][0]
            delta = aim-plan['aim']-adjustment*plan['speed']*plan['frame'][0]
            distance = np.linalg.norm(delta)
            if cov[0,0]>.035**2 or distance>(.45 if len(state)==3 else .15):
                continue
            if distance>.15:
                delta *= .15/distance
            first = tick+16
            end = plan['entry']-45
            clock = np.arange(first,end)*DT
            blend = smooth((clock-first*DT)/min(2.,meet-.48-first*DT))*smooth((end*DT-clock)/1.45)
            rate = np.gradient(blend,DT)
            change = np.stack((blend,rate,np.gradient(rate,DT)),1)[:,:,None]*delta
            elapsed = (perf_counter()-started)*1000
            if elapsed>100 or np.abs(change[:,2]).max()>.55:
                continue
            section = slice(first,end)
            update = command.new_tensor(change)
            command[section,slot] += update[:,:,None]
            empty[section,slot] += update[:,:,None]
            path[section,slot] += update
            force[section,slot] += .15*update[:,2,None]
            plan['reference'][section] += change
            plan['aim'] += delta
            self.events.append(dict(slot=slot,tick=tick,delta=delta.tolist(),meet=adjusted,ms=elapsed))
