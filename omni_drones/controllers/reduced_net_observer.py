"""Reduced net mechanics and causal contact evidence from perimeter sensors."""

from math import exp, isfinite, tau

import torch


class ReducedNetObserver:
    period = .008

    def __init__(self, template, calibration, net_mass=.4):
        self.spans = tuple(calibration['spans_m'])
        self.masses = tuple(calibration['masses_kg'])
        self.sag_table = template.new_tensor(calibration['sag_m'])
        self.frequency = tuple(calibration['mode_hz'])
        self.damping = float(calibration['damping_ratio'])
        self.tilt = float(calibration['tilt_participation'])
        self.force_participation = float(calibration['force_participation'])
        self.vertical_compliance = float(calibration['vertical_compliance_m'])
        self.contact = calibration['contact']
        self.momentum_s = float(calibration.get('momentum_s',0.))
        self.momentum_gain = float(calibration.get('momentum_gain',0.))
        self.vertical_tau = float(calibration.get('vertical_tau_s',.035))
        if not 0.<=self.momentum_gain<=1. or not 0.<self.vertical_tau<=.2 or not 0.<=self.momentum_s<=.5:
            raise ValueError('Invalid perimeter filter parameters')
        self.net_mass = float(net_mass)
        if (self.sag_table.shape != (len(self.masses),len(self.spans),len(self.spans))
                or not self.sag_table.isfinite().all() or (self.sag_table <= 0.).any()
                or any(len(axis)<2 or any(not isfinite(x) for x in axis)
                       or any(left>=right for left,right in zip(axis,axis[1:])) for axis in (self.spans,self.masses))
                or len(self.frequency)!=2 or any(not 0.<value<=20. for value in self.frequency)
                or not 0.<self.damping<=2. or not 0.<=self.tilt<=1.
                or not 0.<=self.force_participation<=1. or not 0.<=self.vertical_compliance<=.15
                or any(not 0.<self.contact[name]<float('inf')
                       for name in ('unload_n','stretch_m_s','slowdown_m_s'))):
            raise ValueError('Invalid perimeter mechanics parameters')
        self.knots = [template.new_tensor(axis) for axis in (self.spans,self.masses)]
        self.reset()

    def reset(self):
        self.vertical_force = self.momentum_velocity = None
        self.displacement = self.rate = self.reaction = self.settled_force = None
        self.suspect = self.sag = self.sag_rate = self.closing_loss = self.reference_closing = None

    @staticmethod
    def interval(axis, value):
        bounded = value.clamp(axis[0],axis[-1]).contiguous()
        lower = (torch.searchsorted(axis,bounded,right=True)-1).clamp(0,len(axis)-2)
        return lower,(bounded-axis[lower])/(axis[lower+1]-axis[lower])

    def equilibrium(self, across, along, mass):
        span_knots,mass_knots = self.knots
        side,side_fraction = self.interval(span_knots,across)
        length,length_fraction = self.interval(span_knots,along)
        load,load_fraction = self.interval(mass_knots,mass)
        def surface(index):
            near = torch.lerp(self.sag_table[index,side,length],self.sag_table[index,side+1,length],side_fraction)
            far = torch.lerp(self.sag_table[index,side,length+1],self.sag_table[index,side+1,length+1],side_fraction)
            return torch.lerp(near,far,length_fraction)
        return torch.lerp(surface(load),surface(load+1),load_fraction)

    def step(self,corners,velocity,reaction,extension_rate,target_pos,forward,speed,lost,mass,target_vel=None):
        across = ((corners[...,1,:]-corners[...,0,:])+(corners[...,3,:]-corners[...,2,:]))*.5
        along = ((corners[...,2,:]-corners[...,0,:])+(corners[...,3,:]-corners[...,1,:]))*.5
        normal = torch.linalg.cross(along,across)
        normal = torch.nn.functional.normalize(torch.where(normal[...,2:]<0.,-normal,normal),dim=-1)
        rim,rim_velocity = corners.mean(-2),velocity.mean(-2)
        force = reaction.sum(-2)
        moment = torch.linalg.cross(corners-rim[...,None,:],reaction).sum(-2)
        if self.reaction is None:
            self.vertical_force = force[...,2]
            self.reaction = force
            self.settled_force = force
        valid = (~lost)[...,None].to(force)
        self.reaction = torch.lerp(self.reaction,force,(1.-exp(-self.period/.035))*valid)
        unload = self.settled_force[...,2]-self.reaction[...,2]
        self.settled_force = torch.lerp(self.settled_force,self.reaction,(1.-exp(-self.period/.12))*valid)

        supported_mass = self.net_mass+mass
        sag = self.equilibrium(across.norm(dim=-1),along.norm(dim=-1),mass)
        pressure = torch.stack((-moment[...,1],moment[...,0]),-1)/self.reaction[...,2:].clamp_min(3.)
        self.vertical_force = torch.lerp(self.vertical_force,force[...,2],(1.-exp(-self.period/self.vertical_tau))*valid[...,0])
        effective_weight = (self.vertical_force/(9.81*supported_mass)-1.).clamp(-1.,1.)
        force_axis = self.reaction[...,:2]/(9.81*supported_mass[...,None])
        vertical = -sag*(1.-self.tilt*(1.-normal[...,2]))-self.vertical_compliance*effective_weight
        horizontal = -sag[...,None]*(self.tilt*normal[...,:2]+self.force_participation*force_axis)
        horizontal += (.15*pressure).clamp(-.06,.06)
        equilibrium = torch.cat((horizontal,vertical[...,None]),-1)
        if self.displacement is None:
            self.displacement = equilibrium
            self.rate = torch.zeros_like(equilibrium)
        omega = equilibrium.new_tensor([self.frequency[0],self.frequency[0],self.frequency[1]])*tau
        error = (equilibrium-self.displacement)*valid
        self.rate = (self.rate+self.period*omega.square()*error)/(1.+2.*self.damping*self.period*omega)
        self.displacement = self.displacement+self.period*self.rate
        center,net_velocity = rim+self.displacement,rim_velocity+self.rate
        if self.momentum_s:
            vertical_speed = net_velocity[...,2]
            if self.momentum_velocity is None:
                self.momentum_velocity = vertical_speed.clone()
            inertial = self.momentum_velocity+self.period*9.81*effective_weight
            self.momentum_velocity = torch.lerp(vertical_speed,inertial,exp(-self.period/self.momentum_s)*valid[...,0])
            net_velocity[...,2] = torch.lerp(vertical_speed,self.momentum_velocity,self.momentum_gain)
            self.rate[...,2] = net_velocity[...,2]-rim_velocity[...,2]
        self.sag,self.sag_rate = -self.displacement[...,2],rim_velocity[...,2]-net_velocity[...,2]

        target_vel = torch.zeros_like(target_pos) if target_vel is None else target_vel
        target_speed = (target_vel*forward).sum(-1)
        relative_velocity = net_velocity-target_vel
        relative_rim_velocity = rim_velocity-target_vel
        self.reference_closing = speed-target_speed
        self.closing_loss = self.reference_closing-(relative_velocity*forward).sum(-1)
        rim_loss = self.reference_closing-(relative_rim_velocity*forward).sum(-1)
        relative = target_pos-rim
        fore = (relative*forward).sum(-1)
        lateral = (relative[...,:2]-fore[...,None]*forward[...,:2]).norm(dim=-1)
        height = relative[...,2]
        ahead = torch.where(height<-.44,-.10,.46)
        near = (fore> -1.1)&(fore<ahead)&(lateral<.45)&(height.abs()<.88)&~lost
        stretch = extension_rate.norm(dim=-1).amax(-1)
        unloading = (unload>self.contact['unload_n'])&(stretch>self.contact['stretch_m_s'])
        deceleration = (rim_loss>self.contact['slowdown_m_s'])&(stretch>.18)
        self.suspect = near & ((rim_loss>.30) | unloading)
        return center,net_velocity,near & (unloading | deceleration)
