"""Shared-time minimum-snap centre, internal forces and clamped formation spline."""

import numpy as np
from scipy.optimize import minimize
import torch

from .net_minco import ARMS, ForestProblem


NOMINAL_MASS = .6


def spline(seconds, knots, phase, index):
    slope = (knots[1:]-knots[:-1])/seconds[:,None]
    off = torch.diag(seconds,1)
    matrix = off+off.T+torch.diag(2.*(torch.nn.functional.pad(seconds,(1,0))+torch.nn.functional.pad(seconds,(0,1))))
    rhs = 6.*(torch.nn.functional.pad(slope,(0,0,0,1))-torch.nn.functional.pad(slope,(0,0,1,0)))
    curvature = torch.linalg.solve(matrix,rhs)
    left,right = curvature[index],curvature[index+1]
    duration = seconds[index,None]
    fraction = phase[...,None]
    other = 1.-fraction
    value = knots[index]*other+knots[index+1]*fraction
    value = value+duration.square()/6.*((other**3-other)*left+(fraction**3-fraction)*right)
    rate = slope[index]+duration/6.*((1.-3.*other.square())*left+(3.*fraction.square()-1.)*right)
    return value,rate,other*left+fraction*right


def formation_motion(pose,rate,acceleration):
    yaw = pose[...,0]
    rotation = torch.stack((yaw.cos(),yaw.sin(),-yaw.sin(),yaw.cos()),-1).reshape(*yaw.shape,2,2)
    signs = pose.new_tensor(ARMS[:,:2])*.5
    def rotate(values):
        return (signs*values[...,None,1:])@rotation
    def turn(values):
        return torch.stack((-values[...,1],values[...,0]),-1)
    arms = rotate(pose)
    radial = rotate(rate)
    omega = rate[...,0,None,None]
    speed = radial+omega*turn(arms)
    acc = rotate(acceleration)+2.*omega*turn(radial)+acceleration[...,0,None,None]*turn(arms)-omega.square()*arms
    return arms,speed,acc


def distance(field,points,step):
    query = points/step+points.new_tensor([size//2 for size in field.shape])
    east,north = query.floor().long().unbind(-1)
    east,north = east.clamp(0,field.shape[0]-2),north.clamp(0,field.shape[1]-2)
    along,across = query[...,0]-east,query[...,1]-north
    lower = torch.lerp(field[east,north],field[east+1,north],along)
    upper = torch.lerp(field[east,north+1],field[east+1,north+1],along)
    return torch.lerp(lower,upper,across)


def net_force(acceleration,internal):
    return NOMINAL_MASS/4*acceleration[...,None,:]+internal-internal.mean(-2)[...,None,:]


class JointForest(ForestProblem):
    def __init__(self,solver,times,states,limits,field,profile,fixed=False,morph=False):
        super().__init__(solver,times,states,limits,.84,0.,field)
        self.seed = torch.as_tensor(profile,dtype=torch.float64)
        self.fixed = fixed
        self.morph = morph
        self.span_limits = (.90,1.68) if morph else (.95,1.25)
        self.settle = False
        self.initial = np.r_[self.initial,np.zeros(3*(len(times)-2))]

    def configuration(self,delta):
        knots = self.seed+torch.nn.functional.pad(delta.reshape(-1,3)*.1,(0,0,1,1))
        if self.settle:
            knots = knots.clone()
            knots[1,1:] = self.seed[0,1:]
        return knots

    def motion(self,seconds,knots,phase,index):
        if not self.settle:
            return spline(seconds,knots,phase,index)
        heading = spline(seconds,knots[:,:1],phase,index)
        spans = spline(seconds[1:],knots[1:,1:],phase,(index-1).clamp_min(0))
        return tuple(torch.cat((angle,torch.where((index==0)[...,None],knots[0,1:] if order==0 else 0.,width)),-1)
                     for order,(angle,width) in enumerate(zip(heading,spans)))

    @torch.enable_grad()
    def evaluate(self,vector):
        duration,states = self.knots(vector)
        seconds = torch.tensor(duration,requires_grad=True)
        coeff = torch.tensor(self.solver.forward(duration,states),requires_grad=True)
        count = len(duration)
        variables = torch.tensor(vector[-3*(count-1):],requires_grad=True)
        knots = self.configuration(variables)
        phase = self.fraction[None].expand(count,-1)
        index = torch.arange(count)[:,None].expand_as(phase)
        pose,rate,acc = self.motion(seconds,knots,phase,index)
        arms,relative,angular = formation_motion(pose,rate,acc)
        clock = seconds[:,None,None]*phase[...,None]
        powers = torch.arange(8,dtype=torch.float64)
        factors = torch.ones_like(powers)
        values = []
        for order in range(5):
            values.append((clock**(powers-order).clamp_min(0)*factors)@coeff)
            factors = factors*(powers-order)
        position,velocity,acceleration,jerk,snap = [value[...,:3] for value in values]
        internal,change = [value[...,3:].reshape(count,-1,4,3) for value in values[:2]]
        total = acceleration+position.new_tensor([0.,0.,9.81])
        force = net_force(total,internal)
        slew = net_force(jerk,change)
        center = position[...,None,:2]
        machine = center+(.78 if self.morph else 1.)*arms
        sway = .135*acceleration[...,None,:2]
        points = torch.cat((machine+sway, machine+.5*sway, machine, center-.035*acceleration[...,None,:2]),-2)
        lag = .12*relative.norm(dim=-1)
        tracking = .075+.012*velocity.norm(dim=-1,keepdim=True)
        load_radius = .28 if self.morph else .49
        radius = torch.cat((.26+tracking+lag,.07+tracking+lag,.045+tracking+lag,load_radius+tracking),-1)
        gap = distance(self.field,points,.05)-radius
        span = .39*pose[...,1:]+.30 if self.morph else .93+.30*(pose[...,1:]-1.25)
        box = torch.cat((pose[...,:1],2.*span),-1)
        corners,_,_ = formation_motion(box,rate,acc)
        boundary = corners[...,[0,1,3,2],:]
        locations = position.new_tensor([0.,.125,.25,.375,.50,.625,.75,.875])
        perimeter = torch.lerp(boundary[...,None,:],boundary.roll(1,-2)[...,None,:],locations[:,None])
        edge_gap = distance(self.field,center+perimeter.flatten(-3,-2),.05)
        reach = torch.nn.functional.pad(arms,(0,1))
        moment = torch.linalg.cross(reach,force-.1*torch.nn.functional.pad(angular,(0,1))).sum(-2)
        bias = internal-internal.mean(-2,keepdim=True)
        radial = torch.nn.functional.normalize(arms,dim=-1)
        preload = .12+.3*(pose[...,1:].mean(-1,keepdim=True)-.95)+.06*(relative*radial).sum(-1)
        tension = (bias[...,:2]*radial).sum(-1)
        cap = torch.lerp(self.limits[:-1,None],self.limits[1:,None],phase)
        minimum,maximum = self.span_limits
        preferred = maximum if self.morph else 1.25
        edge_margin = .035 if self.morph else .085
        loss = (65.*(velocity.norm(dim=-1)-cap).relu().square()+110.*(acceleration.norm(dim=-1)-2.15).relu().square()
                +.012*jerk.square().sum(-1)+.00004*snap.square().sum(-1)+.8*(jerk.norm(dim=-1)-12.).relu().square()
                +1600.*(.06-gap).relu().square().sum(-1)+9000.*(edge_margin-edge_gap).relu().square().sum(-1)+22.*moment.square().sum(-1)
                +.4*bias.square().sum((-2,-1))+.6*(tension-preload).square().sum(-1)
                +300.*(force.norm(dim=-1)*7/6-2.45).relu().square().sum(-1)
                +.002*slew.square().sum((-2,-1))+10.*(slew.norm(dim=-1)*7/6-18.).relu().square().sum(-1)
                +.012*(angular+acceleration[...,None,:2]).square().sum((-2,-1))
                +.025*relative.square().sum((-2,-1))+.25*angular.square().sum((-2,-1))
                +1800.*(rate.abs()-pose.new_tensor([.5,.175,.175])).relu().square().sum(-1)
                +15000.*((pose[...,1:]-maximum).relu().square()+(minimum-pose[...,1:]).relu().square()).sum(-1)
                +.3*(pose[...,1:]-preferred).square().sum(-1)+3.*(pose-torch.lerp(self.seed[:-1,None],self.seed[1:,None],phase[...,None])).square().sum(-1))
        handles = torch.stack((knots[:-1]+rate[:,0]*seconds[:,None]/3.,
                               knots[1:]-rate[:,-1]*seconds[:,None]/3.))[:,:,1:]
        overshoot = (minimum-handles).relu().square()+(handles-maximum).relu().square()
        objective = seconds.sum()+(loss.mean(1)*seconds).sum()+3000.*overshoot.sum()
        objective.backward()
        time_grad,gradient = self.solver.backward(coeff.grad.numpy())
        internal_grad = np.column_stack((gradient[:,:,:2].reshape(-1,6),gradient[:,0,3:]))
        return objective.item(),np.r_[.12*duration*(time_grad+seconds.grad.numpy()),(internal_grad*self.scale).ravel(),variables.grad.numpy()]

    def solve(self,iterations=65):
        bounds = [(-2.5,2.5)]*len(self.initial)
        config = []
        minimum,maximum = self.span_limits
        for yaw,east,north in self.seed[1:-1].numpy():
            config.extend([(-.22,.22),((minimum+.01-east)*10,(maximum-.01-east)*10),
                           ((minimum+.01-north)*10,(maximum-.01-north)*10)])
        bounds[-len(config):] = [(0.,0.)]*len(config) if self.fixed else config
        result = minimize(self.evaluate,self.initial,jac=True,method='L-BFGS-B',bounds=bounds,
                          options={'maxiter':iterations,'maxcor':15})
        self.profile = self.configuration(torch.from_numpy(result.x[-len(config):])).numpy()
        return self.knots(result.x)
