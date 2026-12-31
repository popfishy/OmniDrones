"""Causal load-change detection and incremental net compliance."""

import torch

from .payload_observer import PayloadObserver


class PickupObserver(PayloadObserver):
    compliance = 'legacy'
    columns = ['estimate_kg','raw_kg','unbounded_kg','weight','offset_x','offset_y','rate_x','rate_y',
               'bank_x','bank_y','age_ticks','handover','empty_bias_kg','compensation_kg','net_vz','body_vz',
               'net_vx','vertical_load_n']

    def reset(self):
        super().reset()
        self.mass.zero_()
        self.age_ticks = torch.zeros_like(self.mass,dtype=torch.long)
        self.candidate = torch.zeros_like(self.mass)
        self.estimate = torch.full_like(self.mass,.2)
        self.vertical = torch.zeros_like(self.throttle[:,:,0])
        self.vertical_load = torch.zeros_like(self.mass)
        self.vertical_rate = torch.zeros_like(self.vertical)
        self.history = self.mass.new_zeros((18,len(self.mass),4))
        self.net_impulse = torch.zeros_like(self.mass)
        self.impulse = torch.zeros_like(self.mass)
        self.lead = torch.zeros_like(self.mass)
        self.initial_momentum = torch.zeros_like(self.mass)
        self.filtered_speed = torch.zeros_like(self.mass)
        self.body_speed = torch.zeros_like(self.mass)
        self.steady = torch.zeros_like(self.age_ticks)
        self.handover = torch.zeros_like(self.mass)
        self.ready = torch.zeros_like(self.mass,dtype=torch.bool)
        self.loss = torch.zeros_like(self.mass)

    def weigh(self,flight,conditioning,omega):
        if conditioning:
            super().weigh(flight,True,omega)
            return
        self.loaded_tick += 1
        gravity = self.gravity[2]
        load = flight.force_bias[...,2].sum(1)*self.body_mass-self.empty_bias*gravity
        self.filtered_speed.lerp_(self.velocity[:,2],.24)
        self.body_speed.lerp_(self.imu_velocity[:,:,2].mean(1),.24)
        momentum = self.net_mass*self.filtered_speed+.5*(self.suspended-self.net_mass)*(self.filtered_speed+self.body_speed)
        self.raw = load/gravity-self.suspended
        near = (self.center-self.target).norm(dim=1)<.91
        evidence = (self.raw>.115) | (self.extension.norm(dim=-1).amax(1)>.072)
        if hasattr(self,'detect'):
            evidence = self.detect(near, evidence)
        elif getattr(self,'cruise',0.)>=4.5:
            evidence = self.velocity[:,0]<self.cruise-.79
        self.candidate.copy_(torch.where(near & evidence,self.candidate+1,0.))
        detected = (self.age_ticks>0) | (self.candidate>=3)
        self.age_ticks += detected.long()
        if hasattr(self, 'closing_loss'):
            shock = ((self.closing_loss-1.53)/.58).clamp(0.,1.)
            self.loss = torch.maximum(self.loss,shock*(self.age_ticks>0)*(self.age_ticks<25))
        elif getattr(self,'cruise',0.)>=4.5:
            shock = ((self.cruise-self.velocity[:,0]-1.53)/.58).clamp(0.,1.)
            self.loss = torch.maximum(self.loss,shock*(self.age_ticks>0)*(self.age_ticks<25))
        index = self.loaded_tick%len(self.history)
        onset = self.age_ticks==1
        self.initial_momentum.copy_(torch.where(onset,self.history[index,:,1],self.initial_momentum))
        self.impulse.copy_(torch.where(onset,self.history[:,:,0].sum(0),self.impulse))
        increment = (self.raw-.16*self.filtered_speed)*gravity*self.period
        reaction = -self.stiffness*self.extension-self.damping*self.extension_rate
        reaction *= (3./reaction.norm(dim=-1,keepdim=True).clamp_min(3.))
        self.reaction = reaction
        self.vertical_load = reaction[:,:,2].sum(1)
        net_increment = (self.vertical_load-self.net_mass*gravity)*self.period
        base = self.history[:,:,2].sum(0)+self.net_mass*self.history[index,:,3]
        self.net_impulse.copy_(torch.where(onset,base,self.net_impulse))
        self.net_impulse.add_(net_increment*detected)
        self.history[index] = torch.stack((increment,momentum,net_increment,self.filtered_speed),1)
        self.impulse.add_(increment*detected)
        lead = torch.where(self.velocity.norm(dim=1)>.5,12.,2.).clamp_max(self.loaded_tick-1)
        self.lead.copy_(torch.where(onset,lead,self.lead))
        denominator = (self.age_ticks+self.lead)*self.period*gravity+self.filtered_speed
        self.unbounded = (self.impulse+self.initial_momentum-momentum)/denominator.clamp_min(1.)
        if hasattr(self,'closing_loss') or getattr(self,'cruise',0.)>=4.5:
            denominator = (self.age_ticks+16)*self.period*gravity+self.filtered_speed
            crosscheck = (self.net_impulse-self.net_mass*self.filtered_speed)/denominator.clamp_min(1.)
            fusion = .60*((self.age_ticks-75)/45.).clamp(0.,1.)
            self.unbounded.lerp_(crosscheck+.008,fusion)
        self.weight = (self.age_ticks/90.).clamp_max(1.)
        trusted = ((self.age_ticks>=30) & (self.age_ticks<=180) & ~flight.saturated.any(1)
                   & (omega.norm(dim=-1).amax(1)<3.) & (not self.outage) & torch.isfinite(self.unbounded))
        if hasattr(self,'lost'):
            trusted &= ~self.lost
        if self.variant>=4:
            self.estimate.lerp_(torch.where(trusted,self.unbounded.clamp(.1,.3),self.estimate),.085)
        self.mass.copy_(self.estimate*(self.age_ticks/32.).clamp_max(1.))
        stable = (self.age_ticks>20) & (self.weight>.32) & (self.extension.norm(dim=-1).amax(1)<.11) & (not self.outage)
        self.steady.copy_(torch.where(stable,self.steady+1,0))
        self.ready |= self.steady>=32
        self.handover.add_(self.ready.float()/50.).clamp_max_(1.)
        sag = (self.corners[:,:,2].mean(1)-self.center[:,2])/.52
        self.sag.lerp_(sag,.04)

    def trim(self,normal,reference,payload_position=None):
        force = self.reaction if self.compliance!='legacy' else -self.stiffness*self.extension-self.damping*self.extension_rate
        self.estimate_offset(normal,reference,force,None,self.estimate)
        self.bank.lerp_((.30*(self.offset+.18*self.rate.clamp(-.3,.3))).clamp(-.034,.034),.09)
        arms = self.corners[:,:,:2]-self.corners[:,:,:2].mean(1,keepdim=True)
        trim = ((arms*self.bank[:,None]).sum(-1).clamp(-.035,.035)+.115*(self.estimate[:,None]-.2))*self.handover[:,None]
        if self.variant<4:
            trim.zero_()
        if self.variant>=2:
            gate = (1.-self.age_ticks.float()/135.).clamp(0.,1.)*(self.age_ticks>0)
            disturbance = (force[:,:,2].sum(1)-(self.net_mass+self.mass)*self.gravity[2]).clamp(-4.,8.)
            drive = -.55*disturbance[:,None]
            if self.compliance=='predictive':
                gate = self.protection*(self.age_ticks>0)
                drive = -.55*disturbance[:,None]
                forecast = (self.extension+.06*self.extension_rate).norm(dim=-1)
                risk = (forecast-.079).clamp(0.,.045)
                drive = drive-80.*risk
                margin = (self.estimate*9.81-.10).clamp_min(0.)
                bound = -margin/(self.net_mass+self.estimate)
                drive += (bound[:,None]-drive.mean(1,keepdim=True)).clamp_min(0.)
            elif self.variant>=3:
                forecast = (self.extension+.06*self.extension_rate).norm(dim=-1)
                drive = drive-80.*(forecast-.079).clamp(0.,.045)
                pulse = ((self.age_ticks-25.)/12.).square().mul(-.5).exp()
                forward = (arms*self.forward[:,None,:2]).sum(-1) if hasattr(self,'forward') else arms[:,:,0]
                drive -= (1.2*self.loss*pulse)[:,None]*(forward>0)
            acceleration = (drive*gate[:,None]-15.*self.vertical_rate-64.*self.vertical).clamp(-4.,4.)
            self.vertical_rate.add_(acceleration*self.period).clamp_(-.45,.45)
            self.vertical.add_(self.vertical_rate*self.period).clamp_(-.12,.06)
            trim += self.vertical
            self.vertical_acc = acceleration
        self.metrics = torch.cat((self.estimate[:,None],self.raw[:,None],self.unbounded[:,None],self.weight[:,None],
            self.offset,self.rate,self.bank,self.age_ticks[:,None],self.handover[:,None],self.empty_bias[:,None],
            self.mass[:,None],self.filtered_speed[:,None],self.body_speed[:,None],self.velocity[:,0:1],
            self.vertical_load[:,None]),1)
        return trim
