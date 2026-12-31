"""Causal three-mode flexible-net observer driven by perimeter sensors."""

from math import exp, isfinite

import torch


def mean_edges(points):
    across = ((points[...,1,:]-points[...,0,:])+(points[...,3,:]-points[...,2,:]))*.5
    along = ((points[...,2,:]-points[...,0,:])+(points[...,3,:]-points[...,1,:]))*.5
    normal = torch.linalg.cross(along,across)
    normal = normal*torch.where(normal[...,2:]<0.,-1.,1.)
    normal = torch.nn.functional.normalize(normal,dim=-1)
    return across,along,normal


class ReducedNetObserver:
    period = .008
    time_constants = (.05,.19,.48)

    def __init__(self, template, calibration):
        self.position_weights = template.new_tensor(calibration['position'])
        self.contact_weights = template.new_tensor(calibration['contact'])
        self.threshold = float(calibration['threshold'])
        vertical = calibration.get('vertical_rate')
        self.vertical_weights = template.new_tensor(vertical) if vertical is not None else None
        if (self.position_weights.shape!=(61,3) or self.contact_weights.shape!=(53,)
                or not self.position_weights.isfinite().all() or not self.contact_weights.isfinite().all()
                or not isfinite(self.threshold) or (self.vertical_weights is not None
                and (self.vertical_weights.shape!=(45,) or not self.vertical_weights.isfinite().all()))):
            raise ValueError('Invalid peripheral observer coefficients')
        self.gains = template.new_tensor([1.-exp(-self.period/value) for value in self.time_constants])
        self.reset()

    def reset(self):
        self.history = None
        self.displacement = None
        self.rate = None
        self.suspect = None
        self.sag = None
        self.sag_rate = None
        self.vertical_rate = None

    def contact_threshold(self, rim_height):
        return self.threshold+2.*((rim_height-.40)/.09).clip(0.,1.)

    def rebound_rate(self, position, age, lost):
        slow = position[...,46:61]
        features = (position[...,1:46].unflatten(-1,(3,15))-slow[...,None,:]).flatten(-2)
        observed = (features@self.vertical_weights).clamp(-1.2,1.2)
        if self.vertical_rate is None:
            self.vertical_rate = torch.zeros_like(observed)
        self.vertical_rate = torch.lerp(self.vertical_rate,observed,.45*(~lost).to(observed))
        age = age.to(observed)
        phase = ((age-.55)/.25).clamp(0.,1.)*((4.-age)/.5).clamp(0.,1.)
        return torch.lerp(self.rate[...,2],self.vertical_rate,phase)

    @staticmethod
    def signals(body,corners,velocity,reaction,extension_rate,raw,target,forward,speed):
        across,along,normal = mean_edges(corners)
        body_across,body_along,_ = mean_edges(body)
        rim = corners.mean(-2)
        rim_velocity = velocity.mean(-2)
        lateral = torch.stack((-forward[...,1],forward[...,0],torch.zeros_like(speed)),-1)
        axes = torch.stack((forward,lateral),-1)
        relative = target-rim
        distance = (relative[...,None,:]@axes).squeeze(-2)
        tilt = (normal[...,None,:]@axes).squeeze(-2)
        force = reaction.sum(-2)
        force_xy = (force[...,None,:]@axes).squeeze(-2)
        torque = torch.linalg.cross(corners-rim[...,None,:],reaction).sum(-2)
        momentum = (torque[...,None,:]@axes).squeeze(-2)
        loss = speed-(rim_velocity*forward).sum(-1)
        rate = extension_rate.norm(dim=-1).amax(-1)
        span = torch.stack((across[...,:2].norm(dim=-1),along[...,:2].norm(dim=-1),
                            body_across[...,:2].norm(dim=-1),body_along[...,:2].norm(dim=-1)),-1)
        state = torch.cat((span,span[...,:2].square(),tilt,force_xy,force[...,2:3],momentum,
                           raw[...,None],rim_velocity[...,2:3]),-1)
        contact = torch.cat((distance,relative[...,2:3],loss[...,None],rate[...,None],tilt,
                             force_xy,force[...,2:3],raw[...,None],momentum),-1)
        return state,contact,rim,rim_velocity,axes

    def features(self,state,contact):
        combined = torch.cat((state,contact),-1)
        if self.history is None:
            self.history = combined[...,None,:].expand(*combined.shape[:-1],3,combined.shape[-1]).clone()
        low_state,low_contact = self.history.split((state.shape[-1],contact.shape[-1]),-1)
        ones = torch.ones_like(state[...,:1])
        position = torch.cat((ones,state,low_state.flatten(-2)), -1)
        detection = torch.cat((ones,contact,(contact[...,None,:]-low_contact).flatten(-2)), -1)
        self.history = torch.lerp(self.history,combined[...,None,:],self.gains[:,None])
        return position,detection

    def step(self,body,corners,velocity,reaction,extension_rate,raw,target,forward,speed,lost,age):
        state,contact,rim,rim_velocity,axes = self.signals(body,corners,velocity,reaction,extension_rate,raw,target,forward,speed)
        position,features = self.features(state,contact)
        modes = position@self.position_weights
        displacement = (axes*modes[...,None,:2]).sum(-1)
        displacement[...,2] = modes[...,2].clamp(-.65,-.18)
        gravity_sag = .58-.17*state[...,:2].mean(-1)+.012*state[...,13].clamp(0.,.4)
        settled = ((age.to(displacement)-1.0)/.5).clamp(0.,1.)
        displacement[...,2] = displacement[...,2].lerp(-gravity_sag,settled)
        if self.displacement is None:
            self.displacement = displacement
            self.rate = torch.zeros_like(displacement)
        prediction = self.displacement+self.period*self.rate
        error = (displacement-prediction).masked_fill(lost[...,None],0.)
        self.displacement = prediction+.32*error
        self.rate = (.86*self.rate+.055/self.period*error).clamp(-2.5,2.5)
        near = (contact[...,0].abs()<.85)&(contact[...,1].abs()<.45)&(contact[...,2].abs()<.88)
        contact_score = features@self.contact_weights
        threshold = self.contact_threshold(-contact[...,2])
        self.suspect = near&(contact_score>threshold-.4)&~lost
        confirmed = near&(contact_score>threshold)&~lost
        self.sag = -self.displacement[...,2]
        velocity = rim_velocity+self.rate
        vertical_rate = self.rate[...,2]
        if self.vertical_weights is not None:
            vertical_rate = self.rebound_rate(position,age,lost)
            velocity[...,2] = rim_velocity[...,2]+vertical_rate
        self.sag_rate = -vertical_rate
        return rim+self.displacement,velocity,confirmed
