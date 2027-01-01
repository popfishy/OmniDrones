"""Causal multi-heading load observation and bounded acceleration corrections."""

from collections import deque

import torch


from omni_drones.utils.torch import euler_to_quaternion, quat_mul
from .pickup import PickupObserver


def safe_residual(action, previous, extension, spacing, reserve, saturated):
    target = torch.nan_to_num(action).clamp(-1,1)*action.new_tensor([1.,1.,1.5])
    target *= 1.8/target.norm(dim=-1,keepdim=True).clamp_min(1.8)
    proposed = previous + (.18*(target-previous)).clamp(-.10,.10)
    scale = torch.minimum((.11-extension)/.015,(spacing[:,None]-.6)/.18)
    scale = torch.minimum(scale,reserve/.25).clamp(0.,1.)
    scale = scale.masked_fill(saturated | ~torch.isfinite(action).all(-1),0.)
    return proposed*scale[...,None],scale


def axial_relief(extension, forecast, gain):
    length = extension.norm(dim=-1)
    demand = (forecast-.092).clamp(0.,.040)*((length-.055)/.025).clamp(0.,1.)
    direction = extension/length.clamp_min(.01)[...,None]
    return direction*(gain[:,None]*demand).clamp(0.,2.)[...,None]


def terminal_damping(velocity_error, remaining, gain):
    blend = ((3.-remaining)/.8).clamp(0.,1.)
    demand = -velocity_error*(gain*blend.square()*(3.-2.*blend))[:,None]
    return demand*(.9/demand.norm(dim=-1,keepdim=True).clamp_min(.9))


def front_ceiling(available, previous, step, front, unload):
    limit = (previous-step).clamp_min(0.)
    return torch.where(front & unload[:,None],torch.minimum(available,limit),available)


def tension_ceiling(remaining, closing, previous, step, period, deadline):
    time = remaining.clamp_min(0.)/closing.clamp_min(.001)
    time = torch.where(closing>.02,time,torch.full_like(time,1.))
    horizon = torch.minimum(time,deadline)
    capacity = ((horizon-.016)/period).floor().clamp_min(0.)*step
    return torch.maximum(previous-step,capacity).clamp_min(0.)


def impact_phase(phase, onset, confirmed, suspect, previous, period):
    elapsed = (phase-onset).clamp_min(0.)
    blend = (elapsed/.30).clamp(0.,1.)
    blend = blend.square()*(3.-2.*blend)
    goal = (-onset).clamp(-.12,.16)*blend*confirmed
    goal *= ((1.45-elapsed)/.55).clamp(0.,1.)
    return previous+(goal-previous).clamp(-.35*period,.35*period)*torch.maximum(suspect,confirmed.float())


def braking_bank(preview, forward, estimate, handover, speed):
    braking = -(preview[:,1:,2]*forward[:,None]).sum(-1).mean(1)
    light = ((.16-estimate)/.045).clamp(0.,1.)
    moving = ((speed-2.)/1.5).clamp(0.,1.)
    return .85*light*handover*moving*(braking/2.5).clamp(0.,1.)


class ContinuousPickup(PickupObserver):
    reduced = None

    def use_perimeter(self, calibration):
        from .reduced_net_observer import ReducedNetObserver
        if self.mode!='S4':
            raise ValueError('12-point pickup requires the blind S4 observer')
        self.reduced = ReducedNetObserver(self.gravity,calibration,self.net_mass)

    def configure(self, cases, axes, method):
        self.axes = axes
        self.forward = axes[:,0]
        self.method = method
        self.variant = 4
        self.speed = axes.new_tensor([case['speed'] for case in cases])
        self.sensors = axes.new_tensor([case['sensors'] for case in cases])
        self.attitude_bias = euler_to_quaternion(axes.new_tensor([case['attitude'] for case in cases]))
        self.slots = torch.arange(len(cases),device=axes.device)
        self.noise[:,:,:16] *= self.sensors[None,:,None,2:3]/.002
        self.noise[:,:,17:] *= self.sensors[None,:,None,5:6]/.020
        self.gyro = torch.stack([torch.randn(len(self.noise),4,3,generator=torch.Generator().manual_seed(case['id']+182))
                                 for case in cases],1).to(axes)*self.sensors[None,:,None,4:5]
        self.reset()

    def reset(self):
        super().reset()
        self.target_vel = None
        if self.reduced is not None:
            self.reduced.reset()
        self.packets = deque(maxlen=5)
        self.action = torch.zeros_like(self.imu_velocity)
        self.delta = torch.zeros_like(self.action)
        self.correction = torch.zeros_like(self.mass)
        self.response = torch.zeros_like(self.mass)
        self.gate = torch.zeros_like(self.mass)
        self.filtered = torch.zeros_like(self.vertical)
        self.filtered_rate = torch.zeros_like(self.action)
        self.policy = None
        self.last_bias = torch.zeros_like(self.mass)
        self.extension = torch.zeros_like(self.action)
        self.drift_rate = torch.zeros_like(self.offset)
        self.impact_drop = torch.zeros_like(self.mass)
        self.rear_peak = torch.zeros_like(self.mass)
        self.chord = None
        self.chord_rate = torch.zeros_like(self.vertical)
        self.unload_bound = torch.zeros_like(self.vertical)
        self.onset = torch.zeros_like(self.mass)
        self.phase_shift = torch.zeros_like(self.mass)
        self.protection = torch.zeros_like(self.mass)
        self.settled = torch.zeros_like(self.age_ticks)
        self.settled_out = torch.zeros_like(self.ready)

    def predict_release(self, length, direction, span, allocator, available):
        if self.chord is not None:
            self.chord_rate.lerp_(((length-self.chord)/self.period).clamp(-1.,1.),.22)
        self.chord = length
        age = self.age_ticks*self.period
        front = ((self.position-self.position.mean(1,keepdim=True))*self.forward[:,None]).sum(-1)>0.
        recoil = (self.rear_peak>.093)&(self.impact_drop>1.85)&(age>.14)&(age<.45)
        deadline = torch.where(front & recoil[:,None],.32-age[:,None],1.)
        slack = length-(span-.075)
        reserve = torch.minimum(slack,(direction[...,2]-.42)*span)
        margin = .009 if self.reduced is None else .016
        ceiling = tension_ceiling(reserve-margin,-self.chord_rate,allocator.previous,allocator.step,self.period,deadline)
        self.unload_bound = torch.where((self.age_ticks>0)[:,None],ceiling,available)
        return torch.minimum(available,self.unload_bound)

    def anticipate_slack(self, available, previous, step, formation):
        if self.drop_limit is None:
            return available
        early = (self.age_ticks>0) & (self.age_ticks<22) & ~self.lost
        self.impact_drop = torch.maximum(self.impact_drop,self.closing_loss*early)
        unload = (self.drop_limit>0.) & (self.impact_drop>self.drop_limit) & (self.age_ticks<62)
        front = (formation*self.forward[:,None]).sum(-1)>0.
        return front_ceiling(available,previous,step,front,unload)

    def attitude(self, rotation, omega):
        return quat_mul(self.attitude_bias,rotation),omega+self.gyro[self.tick-1]

    def sample(self, markers, acceleration, command, conditioning):
        count = 12 if self.reduced is not None else 16
        markers = markers[:,:count]
        self.imu_velocity.add_((acceleration+.020*self.noise[self.tick,:,17:])*self.period)
        self.packets.append((markers+.002*self.noise[self.tick,:,:count], self.imu_velocity.clone()))
        self.tick += 1
        self.outage = False
        if len(self.packets)<5:
            self.position = command
            return False
        delay = self.sensors[:,3].long()
        elapsed = self.period*delay[:,None,None]
        measured, delayed = [torch.stack(values)[4-delay,self.slots] for values in zip(*self.packets)]
        lost = .5*(1+torch.erf(self.noise[self.tick-1,:,16,0]/1.414214))<self.sensors[:,6]
        self.lost = (lost | ((self.loaded_tick+97)%250 < self.sensors[:,7])) & (not conditioning)
        body = measured[:,:4]
        repeats = count//4-1
        relative = measured[:,4:]-body.repeat(1,repeats,1)
        if not self.initialized:
            self.position = body+elapsed*delayed
            self.relative = relative
            self.relative_rate = torch.zeros_like(relative)
            self.initialized = True
        else:
            self.position += .5*self.period*(self.imu_velocity+self.last_velocity)
            self.relative += self.period*self.relative_rate
            innovation = (body+.5*elapsed*(self.imu_velocity+delayed)-self.position).masked_fill(self.lost[:,None,None],0.)
            self.position += .16*innovation
            self.imu_velocity += .27*innovation
            innovation = (relative-self.relative).masked_fill(self.lost[:,None,None],0.)
            self.relative += .43*innovation
            self.relative_rate += .085/self.period*innovation
        self.last_velocity.copy_(self.imu_velocity)
        points = self.relative+elapsed*self.relative_rate+self.position.repeat(1,repeats,1)
        self.endpoint,self.corners = points[:,:8].split(4,dim=1)
        tip_rate,corner_rate = self.relative_rate[:,:8].split(4,dim=1)
        self.corner_velocity = self.imu_velocity + corner_rate
        self.corner_history.append(self.relative[:,4:8,:2].clone())
        if len(self.corner_history)==len(self.rate_kernel):
            velocity = (torch.stack(tuple(self.corner_history))*self.rate_kernel[:,None,None,None]).sum(0)
            self.corner_velocity[...,:2] += (velocity-corner_rate[...,:2]).clamp(-.4,.4)
        self.extension = self.corners-self.endpoint
        self.extension_rate = corner_rate-tip_rate
        if self.reduced is not None:
            self.reaction = -self.stiffness*self.extension-self.damping*self.extension_rate
            self.reaction *= 3./self.reaction.norm(dim=-1,keepdim=True).clamp_min(3.)
            self.center,self.velocity,self.contact_evidence = self.reduced.step(
                self.corners,self.corner_velocity,self.reaction,self.extension_rate,self.target,self.forward,
                self.speed,self.lost,self.mass,target_vel=self.target_vel)
            return True
        inner,inner_rate = points[:,8:],self.relative_rate[:,8:]
        self.center = (.48*self.corners+.52*inner).mean(1)
        self.velocity = (self.imu_velocity+.48*corner_rate+.52*inner_rate).mean(1)
        return True

    def detect(self, near, vertical):
        self.filtered_rate.lerp_(self.extension_rate,.20)
        if self.reduced is not None:
            self.closing_loss = self.reduced.closing_loss
            self.suspect = self.reduced.suspect
            self.response.lerp_(self.suspect.float(),.45)
            return torch.where(self.speed>=4.5,self.contact_evidence,vertical)&~self.lost
        self.closing_loss = self.speed-(self.velocity*self.forward).sum(1)
        if self.target_vel is not None:
            expected = self.speed[:,None]*self.forward-self.incoming_velocity
            closing_axis = torch.nn.functional.normalize(expected,dim=1)
            self.closing_loss = expected.norm(dim=1)-((self.velocity-self.target_vel)*closing_axis).sum(1)
        stretch = self.filtered_rate.norm(dim=-1).amax(1)>.22
        impulse = (self.raw-self.last_bias)>.065
        self.last_bias.lerp_(self.raw,.10)
        slowing = self.closing_loss>.33
        self.suspect = near & (slowing | (stretch & impulse)) & ~self.lost
        self.response.lerp_(self.suspect.float(),.45)
        distance = ((self.target-self.center)*self.forward).sum(1)
        confirmed = (distance<.40) & ((self.closing_loss>.79) | ((self.closing_loss>.68) & stretch & impulse))
        return torch.where(self.speed>=4.5,confirmed,vertical) & ~self.lost

    def synchronize(self, phase):
        detected = self.age_ticks>0
        lag = (self.sensors[:,3]+7.)*self.period
        self.onset = torch.where(self.age_ticks==1,phase-lag,self.onset)
        self.phase_shift = impact_phase(phase,self.onset,detected,self.response,self.phase_shift,self.period)
        quiet = (self.handover>=1.) & (self.extension.norm(dim=-1).amax(1)<.095)
        quiet &= (self.rate.norm(dim=1)<.4) & (self.filtered_speed.abs()<.36) & ~self.lost
        reserve = self.vertical_load-(self.net_mass+self.estimate)*9.81
        quiet &= (self.estimate>=.18) | (reserve.abs()<2.5)
        self.settled = torch.where(quiet,self.settled+1,0)
        self.settled_out |= self.settled>=22
        demand = torch.where(detected,(~self.settled_out).float(),.25*self.response)
        self.protection += (demand-self.protection).clamp(-.025,.09)
        return self.phase_shift

    def correct(self, controller, rotation, omega, position, velocity):
        extension = self.extension.norm(dim=-1)
        forecasts = [(self.extension+horizon*self.filtered_rate).norm(dim=-1) for horizon in (.04,.08,.16)]
        predicted = torch.maximum(extension,torch.stack(forecasts).amax(0))
        self.filtered.lerp_(predicted,.22)
        reference = self.preview[:,0]
        separation = self.position[:,:,None]-self.position[:,None,:]
        spacing = (separation.norm(dim=-1)+torch.eye(4,device=position.device)*10).amin((1,2))
        reserve = 2.5-controller.corner_force
        relative = self.target-self.center
        closing = self.reduced.reference_closing.clamp_min(.1) if self.reduced is not None else self.speed
        eta = (relative*self.forward).sum(1)/closing
        if self.target_vel is not None:
            approach = self.speed[:,None]*self.forward-self.target_vel
            eta = (relative*approach).sum(1)/approach.square().sum(1).clamp_min(.01)
        prepare = ((.32-eta.abs())/.20).clamp(0.,1.)*(self.age_ticks==0)
        result = torch.zeros_like(position)
        predictive = self.compliance=='predictive'
        if getattr(self,'anticipatory',False) and not predictive:
            early = (self.age_ticks>0)&(self.age_ticks<23)&~self.lost
            self.impact_drop = torch.maximum(self.impact_drop,self.closing_loss*early)
            age = self.age_ticks*self.period
            heavy = ((self.rear_peak-.085)/.017).clamp(0.,1.)
            front = ((self.position-self.position.mean(1,keepdim=True))*self.forward[:,None]).sum(-1)>0.
            pulse = torch.exp(-.5*((age-.285)/.088).square())
            speed_error = (self.filtered_speed-reference[:,1,2]).clamp(-.45,.45)
            damping = ((age-.4)/.2).clamp(0.,1.)*((2.6-age)/.5).clamp(0.,1.)
            result[...,2] -= (heavy*pulse*1.65)[:,None]*front
            light = ((.185-self.estimate)/.045).clamp(0.,1.)
            result[...,2] -= ((1.8+2.2*light)*damping*speed_error*(~self.lost))[:,None]
        if getattr(self,'catch_relief',False) and not predictive:
            front = ((position-position.mean(1,keepdim=True))*self.forward[:,None]).sum(-1)>0.
            rear = (extension*(~front)).sum(1)*.5
            early = (self.age_ticks>0)&(self.age_ticks<=25)&~self.lost
            self.rear_peak = torch.maximum(self.rear_peak,rear*early)
            load = ((self.rear_peak-.085)/.022).clamp(0.,1.)
            age = self.age_ticks*self.period
            yield_acc = -3.65*torch.exp(-.5*((age-.245)/.105).square())
            restore = 1.35*torch.exp(-.5*((age-.61)/.14).square())
            result[...,2] += (load*(yield_acc+restore))[:,None]*front
            light = ((.18-self.estimate)/.06).clamp(0.,1.)*self.handover
            damping = (self.filtered_speed-reference[:,1,2]).clamp(-.35,.35)
            result[...,2] -= (light*damping*1.3*((2.2-age)/.6).clamp(0.,1.))[:,None]
        if self.settle_gain is not None:
            self.drift_rate.lerp_(self.velocity[:,:2]-reference[:,1,:2],.16)
            remaining = (self.horizons-self.tick)*self.period
            result[...,:2] += terminal_damping(self.drift_rate,remaining,self.settle_gain)[:,None]
        if predictive:
            early = (self.age_ticks>0)&(self.age_ticks<=25)&~self.lost
            self.impact_drop = torch.maximum(self.impact_drop,self.closing_loss*early)
            arms = self.position-self.position.mean(1,keepdim=True)
            longitudinal = (arms*self.forward[:,None]).sum(-1)
            self.rear_peak = torch.maximum(self.rear_peak,.5*(extension*(longitudinal<0)).sum(1)*early)
            risk = ((self.rear_peak-.085)/.020).clamp(0.,1.)
            age = self.age_ticks*self.period
            release = torch.exp(-.5*((age-.26)/.105).square())
            recovery = torch.exp(-.5*((age-.62)/.15).square())
            result[...,2] += (risk*(-5.*release+1.2*recovery))[:,None]*(longitudinal>0)
            light = ((.2-self.estimate)/.08).clamp(0.,1.)
            recovery = (self.filtered_speed-reference[:,1,2]).clamp(-.45,.45)
            active = self.protection*self.weight*(~self.lost)
            result[...,2] -= ((1.8+2.2*light)*recovery*active)[:,None]
            slip = (self.offset+.16*self.rate).clamp(-.30,.30)
            tilt = (controller.previous_normal*self.forward).sum(-1).clamp_min(0.)
            pitch = (longitudinal/longitudinal.abs().amax(1,keepdim=True).clamp_min(.3)).clamp(-1.,1.)
            incline = (tilt-.68).clamp_min(0.)
            pitch_reserve = ((1.85-self.impact_drop)/.15).clamp(0.,1.)
            leveling = 1.5*light*active*tilt+(6.*incline+16.*(tilt-.84).clamp_min(0.)*pitch_reserve)*self.protection
            leveling += braking_bank(self.preview,self.forward,self.estimate,self.handover,
                                     (self.velocity*self.forward).sum(1))
            result[...,2] += leveling[:,None]*pitch
            relative_speed = self.velocity-self.imu_velocity.mean(1)
            impact = active*(1.-self.handover)*(1.-light)
            result[...,:2] += (impact[:,None]*(2.8*relative_speed[:,:2]+2.5*light[:,None]*slip))[:,None]
        result[...,2] -= .40*self.response[:,None]*(self.age_ticks[:,None]<5)
        result[...,2] -= .15*prepare[:,None]*(self.filtered>.088)
        if self.method!='M1':
            safety = ((.119-self.filtered.amax(1))/.018).clamp(.0,1.)
            stable = ((controller.previous_normal[:,2]-.66)/.25).clamp(0.,1.)
            stable *= (1.-self.rate.norm(dim=-1).clamp_max(.5))*(~self.lost)
            confidence = self.handover*stable*safety
            self.gate += (confidence-self.gate).clamp(-.025,.016)
            excess = (self.filtered-.100).clamp(0.,.025)
            if not predictive:
                result[...,2] -= 24.*excess+20.*(self.filtered-.11).clamp(0.,.02)
            if self.relief is not None:
                result += axial_relief(self.extension,self.filtered,self.relief*self.handover)
            if getattr(self,'impact_gain',0.):
                active = ((eta<.35)&(eta>-.95)&(self.age_ticks<115)&~self.lost).float()
                prediction = (self.extension+.075*self.filtered_rate).norm(dim=-1)
                result += axial_relief(self.extension,prediction,self.impact_gain*active)
            if getattr(self,'recoil_gain',0.):
                age = self.age_ticks*self.period
                active = ((age-.21)/.10).clamp(0.,1.)*((.82-age)/.12).clamp(0.,1.)*(~self.lost)
                prediction = (self.extension+.105*self.filtered_rate).norm(dim=-1)
                result += axial_relief(self.extension,prediction,self.recoil_gain*active)
            support = (self.vertical_load-(self.net_mass+self.mass)*9.81)
            risk = (-support-1.).clamp(0.,2.)*(self.age_ticks>55)
            if not predictive:
                result[...,2] += .10*risk[:,None]
            if self.method!='M2':
                preview = self.preview[:,1:,2].mean(1)-reference[:,2]
                tracking = (self.preview[:,1,1]-reference[:,1])/.08
                slip = self.offset+.18*self.rate.clamp(-.3,.3)
                result[...,:2] += self.gate[:,None,None]*(.12*preview[:,:2]+.04*tracking[:,:2]-.6*slip)[:,None].clamp(-.5,.5)
        if self.policy is not None and self.loaded_tick%2==1:
            self.action = self.policy(self,controller,rotation,omega,position,velocity)
        self.delta,scale = safe_residual(self.action,self.delta,self.filtered,spacing,reserve,controller.flight.saturated)
        self.correction = (scale<.999).float().mean(1)
        return result+self.delta@self.axes
