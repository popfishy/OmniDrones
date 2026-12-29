"""One recurrent acceleration residual for all four carriers and all routes."""

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as functional
from .recurrent_residual_mappo import returns, risk_targets


def features(observer, controller, rotation, omega, position, velocity):
    axes = observer.axes.transpose(1,2)
    def local(vector):
        return vector@axes if vector.ndim==3 else (vector[:,None]@axes)[:,0]
    def horizontal(vector):
        return local(functional.pad(vector,(0,1)))[:,:2]
    relative = observer.position-observer.center[:,None]
    reaction = -observer.stiffness*observer.extension-observer.damping*observer.extension_rate
    local_data = torch.cat((local(relative),local(observer.imu_velocity)/5,local(rotation[...,2]),local(rotation[...,0]),
        local(omega)/3,local(position-observer.position),local(velocity-observer.imu_velocity),
        local(observer.extension)*10,local(observer.extension_rate),local(observer.position-observer.endpoint),
        local(reaction)/3,controller.corner_force[...,None]/2.5,controller.flight.saturated[...,None].float(),
        observer.throttle.mean(-1,keepdim=True),
        local(observer.corners-observer.center[:,None]),observer.delta),-1)
    target = local(observer.target-observer.center)*(observer.age_ticks==0)[:,None]
    global_data = torch.cat((local(observer.velocity)/5,local(controller.previous_normal),local(controller.normal_rate),
        horizontal(observer.offset)*5,horizontal(observer.rate),target/10,
        torch.stack((observer.sag,observer.estimate*5,observer.weight,observer.gate,observer.response,
                     observer.lost.float(),observer.target_age.clamp_max(1.),target[:,0]/observer.speed,
                     observer.filtered.amax(1)*10,observer.vertical_load/10),1)),1)
    preview = observer.preview
    speed = preview[:,:,1].norm(dim=-1).clamp_min(.1)
    curvature = torch.linalg.cross(preview[:,:,1],preview[:,:,2]).norm(dim=-1)/speed**3
    route = torch.cat((local(preview[:,:,0]-observer.center[:,None]),local(preview[:,:,1])/5,
                       local(preview[:,:,2])/6,curvature[...,None]),-1).flatten(1)
    return torch.cat((local_data.flatten(1),global_data,route),1).clamp(-5.,5.)


def encoder(size):
    return nn.Sequential(nn.Linear(size,64),nn.ELU(),nn.Linear(64,64),nn.ELU())


class TransportResidual(nn.Module):
    widths = (42*4,26,40)

    def __init__(self):
        super().__init__()
        self.carrier = encoder(self.widths[0]//4)
        self.shared = encoder(self.widths[1])
        self.route = encoder(self.widths[2])
        self.memory = nn.GRU(384,128)
        self.actor = nn.Linear(128,12)
        self.critic = nn.Sequential(nn.Linear(128,64),nn.ELU(),nn.Linear(64,1))
        self.risk = nn.Linear(128,9)
        self.log_std = nn.Parameter(torch.full((12,),-2.6))
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self,obs,hidden=None):
        bodies,shared,route = obs.split(self.widths,dim=-1)
        encoded = self.carrier(bodies.unflatten(-1,(4,-1))).flatten(-2)
        memory,state = self.memory(torch.cat((encoded,self.shared(shared),self.route(route)),dim=-1),hidden)
        return Normal(self.actor(memory),self.log_std.clamp(-4.,-1.8).exp()),self.critic(memory),self.risk(memory),state

    def optimizer(self):
        other = [param for name,param in self.named_parameters() if not name.startswith('critic.')]
        return torch.optim.Adam([dict(params=other,lr=1e-4),dict(params=self.critic.parameters(),lr=3e-4)])

    def update(self,optimizer,records,states,rewards,events,valid):
        obs,action,old,value = [torch.stack(field) for field in zip(*records)]
        advantage,target = returns(rewards[...,None],value,valid)
        labels,mask = risk_targets(events,valid)
        losses = []
        for epoch in range(4):
            for index in torch.randperm(len(states)).tolist():
                window = slice(64*index,64*(index+1))
                selected = valid[window]
                if not selected.any():
                    continue
                dist,predicted,logits,_ = self(obs[window],states[index])
                ratio = (dist.log_prob(action[window]).sum(-1)-old[window])[selected].exp()
                weights = advantage[window][selected].flatten()
                policy = -torch.minimum(ratio*weights,ratio.clamp(.85,1.15)*weights).mean()
                critic = functional.smooth_l1_loss(predicted[selected],target[window][selected])
                risk = functional.binary_cross_entropy_with_logits(logits,labels[window],weight=mask[window].float(),
                    pos_weight=obs.new_full((9,),10.),reduction='sum')/mask[window].sum().clamp_min(1)
                loss = policy+critic+.05*risk-.003*dist.entropy().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                losses.append(torch.stack((policy,critic,risk)).detach())
        return torch.stack(losses).mean(0).tolist()
