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


class IMM:
    def __init__(self):
        self.horizontal = Tracker()
        self.stamp = None
        self.mu = np.array([.5,.5])
        self.means = np.zeros((2,3))
        self.covs = np.array([np.diag([1e5,1e5,0.]),np.diag([1e5,1e5,.25])])

    @staticmethod
    def moments(weights,means,covs):
        mean = weights@means
        residual = means-mean
        return mean, np.tensordot(weights,covs,axes=1)+(residual.T*weights)@residual

    def propagate(self,dt,mix):
        means,covs = self.means.copy(),self.covs.copy()
        weights = self.mu
        if mix:
            switch = -.5*np.expm1(-.002*dt)
            joint = weights[:,None]*np.array([[1.-switch,switch],[switch,1.-switch]])
            weights = joint.sum(0)
            for index in range(2):
                fractions = joint[:,index]/weights[index]
                means[index],covs[index] = self.moments(fractions,self.means,self.covs)
                if index:
                    covs[index,2,2] += fractions[0]*.2**2
        transition = np.array([[[1.,dt,0.],[0.,1.,0.],[0.,0.,0.]],
                               [[1.,dt,.5*dt**2],[0.,1.,dt],[0.,0.,1.]]])
        return weights,(transition@means[...,None])[...,0],transition@covs@transition.transpose(0,2,1)

    def observe(self,stamp,position):
        if self.stamp is not None and stamp<=self.stamp:
            return
        self.horizontal.observe(stamp,position)
        if self.stamp is not None:
            self.mu,self.means,self.covs = self.propagate(stamp-self.stamp,True)
        innovation = position[2]-self.means[:,0]
        variance = self.covs[:,0,0]+.01**2
        gain = self.covs[:,:,0]/variance[:,None]
        self.means += gain*innovation[:,None]
        self.covs -= gain[:,:,None]*self.covs[:,None,0,:]
        likelihood = np.log(self.mu.clip(min=1.e-100))-.5*(np.log(variance)+innovation**2/variance)
        self.mu = np.exp(likelihood-likelihood.max())
        self.mu /= self.mu.sum()
        self.stamp = stamp

    def predict(self,when):
        horizontal,cov = self.horizontal.predict(when)
        vertical,uncertainty = self.moments(*self.propagate(when-self.stamp,False))
        state = np.vstack((horizontal,np.zeros(3)))
        state[:,2] = vertical
        full = np.zeros((3,3,3))
        full[:2,:2,:2] = cov
        full[2] = uncertainty
        return state,full

    def ready(self,now):
        _,cov = self.predict(now)
        return now-self.stamp<.16 and cov[:,0,0].max()<.01**2 and cov[:,1,1].max()<.015**2


def confident(tracker,when,cov,limit):
    if not isinstance(tracker,IMM):
        return cov[0,0]<limit**2
    mode = tracker.mu.argmax()
    if tracker.mu[mode]<.99:
        return False
    _,means,conditional = tracker.propagate(when-tracker.stamp,False)
    bias = means[mode,0]-tracker.mu@means[:,0]
    return max(cov[0,0,0],conditional[mode,0,0]+bias**2)<limit**2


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
    tracker = IMM()
    for stamp in np.arange(-200,1)*.02:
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
        if not (2.85<target[2]<3.6 and target[1]<-10. and confident(tracker,time,cov,limit)):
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
            choices.append((cost,time,angle,target,velocity,state[2,2] if len(state)==3 else 0.))
    if not choices:
        raise ValueError('Unreachable intercept')
    proposals = []
    for _,time,angle,target,velocity,acceleration in sorted(choices,key=lambda item:item[0]):
        if any(abs(angle-other['bearing'])<.16 and abs(time-other['meet'])<.45 for other in proposals):
            continue
        proposals.append(dict(request,target=target,meet=time,bearing=angle,drift=velocity,
                              goal=np.array([target[0]+10.8*np.cos(angle),-.6,3.2])))
        proposals[-1]['accel'] = float(acceleration)
        if not alternatives:
            return proposals[0]
        if len(proposals)>=6:
            break
    return proposals


def hover_ticks(future,mapped=False):
    for tick in range(1,376):
        yield tick
        if future.done() and (not mapped or tick>=int(np.ceil(future.result()[0]['ready_s']/DT))):
            return
    raise TimeoutError('Planning exceeded the physical hover prefix')


def vertical_retarget(clock,meet,drop,velocity):
    from scipy.interpolate import BPoly
    if meet-clock[0]<1.1 or clock[-1]-meet<1.4:
        return None
    curve = BPoly.from_derivatives([clock[0],meet,clock[-1]],[[0.,0.,0.],[drop,velocity,0.],[0.,0.,0.]])
    return np.stack([curve(clock,nu=order) for order in range(3)],1)


class Approach:
    def __init__(self, channels):
        self.channels = channels
        self.events = []
        self.posterior = []

    def deliver(self,now):
        for sensor,tracker in self.channels:
            sensor.deliver(now,tracker)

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
            if hasattr(tracker,'mu') and tick%25==1:
                self.posterior.append(dict(slot=slot,now=now,stamp=tracker.stamp,ca=float(tracker.mu[1]),az=float(state[2,2]) if len(state)==3 else 0.))
            observer.target[slot] = observer.target.new_tensor(state[0])
            observer.target_vel[slot] = observer.target.new_tensor(state[1])
            observer.target_age[slot] = now-tracker.stamp
            changed = hasattr(tracker,'mu') and abs(tracker.mu[1]-plan.get('initial_ca',tracker.mu[1]))>.8
            interval = 25 if changed else 125
            if tick<=plan.get('release_tick',0) or tick%interval or meet-now<1.75:
                continue
            started = perf_counter()
            prediction,cov = tracker.predict(meet)
            if changed and tracker.mu[1]>.99:
                if plan.get('retargeted') or cov[2,0,0]>.075**2:
                    continue
                first,end = tick+16,min(plan['entry']+340,len(plan['reference']))
                delta = prediction[0]-plan['aim']
                if not -1.15<delta[2]<-.10 or prediction[0,2]<1.85 or np.linalg.norm(delta[:2])>.10:
                    continue
                relative = plan['speed']*plan['frame'][0]-prediction[1]
                if not 3.5<np.linalg.norm(relative)<=5.5:
                    continue
                vertical = vertical_retarget(np.arange(first,end)*DT,meet,delta[2],prediction[1,2])
                if vertical is None or abs(vertical[:,2]).max()>1.95:
                    continue
                change = np.zeros((len(vertical),3,3))
                change[:,:,2] = vertical
                if (np.linalg.norm(plan['command'][first:end,2]+change[:,2,None],axis=2).max()>9. or
                        np.linalg.norm(plan['reference'][first:end,2]+change[:,2],axis=1).max()>5.5):
                    continue
                delta[:2] = 0.
                plan['retargeted'] = True
                self.apply(slot,plan,tick,first,end,change,delta,meet,started,command,path,empty,force)
                continue
            if not tracker.ready(now):
                continue
            relative = plan['speed']*plan['frame'][0]-prediction[1]
            error = prediction[0]-plan['aim']
            adjustment = np.clip(.1*error@relative/(relative@relative),-.001,.001)
            adjusted = meet+adjustment
            aim = tracker.predict(adjusted)[0][0]
            delta = aim-plan['aim']-adjustment*plan['speed']*plan['frame'][0]
            distance = np.linalg.norm(delta)
            if not confident(tracker,meet,cov,.035) or distance>(.45 if len(state)==3 else .15):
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
            self.apply(slot,plan,tick,first,end,change,delta,adjusted,started,command,path,empty,force)

    def apply(self,slot,plan,tick,first,end,change,delta,meet,started,command,path,empty,force):
        section = slice(first,end)
        update = command.new_tensor(change)
        command[section,slot] += update[:,:,None]
        empty[section,slot] += update[:,:,None]
        path[section,slot] += update
        force[section,slot] += .15*update[:,2,None]
        plan['reference'][section] += change
        plan['aim'] += delta
        self.events.append(dict(slot=slot,tick=tick,delta=delta.tolist(),meet=meet,ms=(perf_counter()-started)*1000))
