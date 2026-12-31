"""Four-corner MINCO interface. Positions and upward net forces use world XYZ."""

from io import StringIO
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from scipy.interpolate import BPoly, PPoly, CubicSpline
from scipy.optimize import minimize
import torch

from .net_attachment import PROFILES


LEVELS = [(2., 2.), (3., 3.5), (3.5, 4.9), (3.6, 5.749), (3.8, 6.458)]
ARMS = np.array([[-1., 1., 0.], [1., 1., 0.], [-1., -1., 0.], [1., -1., 0.]])


def build(binary):
    source = Path(__file__).with_name('cpp') / 'net_minco.cpp'
    binary.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([shutil.which('clang++') or 'g++', '-std=c++17', '-O3', '-I/usr/include/eigen3',
                    '-I', Path.home()/'.cache/marts/lib/include', source, '-o', binary], check=True)


def geometry(binary, route, speed):
    if route == 'paper-circle':
        output = subprocess.check_output([binary, 'circle'], text=True)
        states = np.loadtxt(StringIO('\n'.join(output.splitlines()[-15:]))).reshape(15, 3, 3)
        states[:, 1] *= speed/3.2
        states[:, 2] *= (speed/3.2)**2
        durations = np.full(14, 1.5*np.pi/2/speed)
        durations[[1,12]] *= .5
        durations[[0,13]] = 8.5/speed
        durations[[4,9]] = 6./speed
        return states, durations
    if route == 'brake-line':
        points = np.array([[-6.,0.,3.2],[-3.,0.,3.2],[0.,0.,3.2],[3.,0.,3.2],[6.,0.,3.2]])
    elif route == 'spatial':
        points = np.array([[-12,0,3.2],[-8,0,3.2],[-4,3,4.2],[0,-3,5],[4,3,4.2],[8,-2,3.5],[12,0,3.2]])
    elif route == 'figure-eight':
        angle = np.linspace(0., 2*np.pi, 25)
        points = np.column_stack((5*np.sin(angle), 3*np.sin(2*angle), 3.8+.6*np.sin(angle)))
    else:
        raise ValueError(route)
    durations = np.linalg.norm(np.diff(points, axis=0), axis=1)/speed
    durations[[0,-1]] *= 1.9
    times = np.r_[0., durations.cumsum()]
    spline = CubicSpline(times, points, bc_type='clamped')
    states = np.stack([spline(times, order) for order in range(3)], axis=1)
    states[[0,-1], 1:] = 0.
    return states, durations


def route_curve(binary,route,speed):
    states,durations = geometry(binary,route,speed)
    if route=='paper-circle':
        delta = np.abs(np.diff(states[:,0],axis=0))
        durations[[0,13]] = 1.25*np.linalg.norm(delta[[0,13]],axis=-1)/speed
        bridges = delta[[4,9]]
        durations[[4,9]] = (np.pi*bridges[:,0]/2+bridges[:,1])/speed
    return BPoly.from_derivatives(np.r_[0.,durations.cumsum()],states)


class Solver:
    def __init__(self, binary):
        self.process = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def close(self):
        self.process.stdin.close()
        self.process.stdout.close()
        if self.process.wait(timeout=5):
            raise RuntimeError('MINCO subprocess failed')

    def send(self, values):
        self.process.stdin.write(' '.join(map(str, values))+'\n')
        self.process.stdin.flush()

    def read(self, rows, columns):
        values = np.fromstring(' '.join(self.process.stdout.readline() for _ in range(rows)), sep=' ')
        if not np.isfinite(values).all() or values.size != rows*columns:
            raise ValueError('Invalid MINCO output')
        return values.reshape(rows,columns)

    def forward(self, times, states):
        self.send([len(times), *times, *states.ravel()])
        return self.read(8*len(times), 15).reshape(-1,8,15)

    def backward(self, gradient):
        self.send([1, *gradient.reshape(-1,15).ravel(order='F')])
        return self.read(1,len(gradient))[0], self.read(len(gradient)-1,45).reshape(-1,3,15)


def sample(coeff, durations, seconds):
    knots = np.r_[0., durations.cumsum()]
    curve = PPoly(coeff[:,::-1].transpose(1,0,2), knots)
    return np.stack([curve(np.clip(seconds,0.,knots[-1]),order) for order in range(3)],axis=1)


class ForestProblem:
    def __init__(self,solver,times,states,limits,half,angle,field,formation=None):
        self.solver = solver
        self.duration = np.diff(times)
        self.states = states.copy()
        self.field = torch.from_numpy(field)
        self.limits = torch.from_numpy(limits)
        self.fraction = torch.linspace(0.,1.,9,dtype=torch.float64)
        rotation = np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
        arms = ARMS.copy()
        arms[:,:2] = arms[:,:2]@rotation*(half-.17)
        self.arms = torch.from_numpy(arms)
        self.initial = np.zeros(len(times)-1+18*(len(times)-2))
        self.scale = np.r_[.04,.04,.12,.12,.22,.22,np.full(12,.04)]
        self.formation = formation
        if formation is not None:
            self.base = torch.tensor([angle,*np.broadcast_to(formation,(2,))],dtype=torch.float64)
            self.initial = np.r_[self.initial,np.zeros(3*len(times))]
            self.field_gradient = torch.stack([torch.from_numpy(axis) for axis in np.gradient(field,.125)],-1)

    def knots(self,vector):
        count = len(self.duration)
        duration = self.duration*np.exp(vector[:count]*.12)
        states = self.states.copy()
        change = vector[count:count+18*(count-1)].reshape(-1,18)*self.scale
        states[1:-1,:,:2] += change[:,:6].reshape(-1,3,2)
        states[1:-1,0,3:] += change[:,6:]
        return duration,states

    @torch.enable_grad()
    def evaluate(self,vector):
        duration,states = self.knots(vector)
        coeff = torch.tensor(self.solver.forward(duration,states),requires_grad=True)
        seconds = torch.tensor(duration,requires_grad=True)
        clock = seconds[:,None,None]*self.fraction[None,:,None]
        powers = torch.arange(8,dtype=torch.float64)
        factors = torch.ones_like(powers)
        values = []
        for order in range(4):
            values.append((clock**(powers-order).clamp_min(0)*factors)@coeff)
            factors = factors*(powers-order)
        position,velocity,acceleration,jerk = [value[:,:,:3] for value in values]
        query = position[:,:,:2]*8+position.new_tensor([size//2 for size in self.field.shape])
        cell = query.floor().long()
        east = cell[:,:,0].clamp(0,self.field.shape[0]-2)
        north = cell[:,:,1].clamp(0,self.field.shape[1]-2)
        along,across = query[:,:,0]-east,query[:,:,1]-north
        left = torch.lerp(self.field[east,north],self.field[east+1,north],along)
        right = torch.lerp(self.field[east,north+1],self.field[east+1,north+1],along)
        gap = torch.lerp(left,right,across)
        cap = torch.lerp(self.limits[:-1,None],self.limits[1:,None],self.fraction)
        total = acceleration+acceleration.new_tensor([0.,0.,9.81])
        internal = values[0][:,:,3:].reshape(len(duration),-1,4,3)
        bias = internal-internal.mean(2,keepdim=True)
        force = total[:,:,None]*.175+bias
        arms = self.arms
        shape_cost = 0.
        if self.formation is not None:
            variables = torch.tensor(vector[-3*(len(duration)+1):].reshape(-1,3),requires_grad=True)
            knots = self.base+variables*.1
            poses = torch.lerp(knots[:-1,None],knots[1:,None],self.fraction[None,:,None])
            rate = torch.diff(knots,dim=0)/seconds[:,None]
            shape_cost = (.02*rate.square().sum(-1)+80.*(rate.abs()-.16).relu().square().sum(-1))[:,None]
            shape_cost = shape_cost+.08*(poses[:,:,1:]-1.25).square().sum(-1)+.1*(poses[:,:,0]-self.base[0]).square()
            def axes_at(angle):
                return torch.stack([angle.cos(),angle.sin(),-angle.sin(),angle.cos()],-1).reshape(*angle.shape,2,2)
            axes = axes_at(poses[:,:,0])
            normal = self.field_gradient[east,north]
            old = (normal@axes_at(self.base[0]).T).abs()
            new = (axes@normal.unsqueeze(-1)).squeeze(-1).abs()
            gap = gap+(old*(.93+.30*(self.base[1:]-1.25))-new*(.93+.30*(poses[:,:,1:]-1.25))).sum(-1)
            planar = (force.new_tensor(ARMS[:,:2])*poses[:,:,None,1:]/2)@axes
            arms = torch.cat([planar,torch.zeros_like(planar[...,:1])],-1)
        torque = torch.linalg.cross(arms.expand_as(force),force).sum(2)
        force_rate = values[1][:,:,3:].reshape_as(force)+.175*jerk[:,:,None]
        loss = (65.*(velocity.norm(dim=-1)-cap).relu().square()+45.*(acceleration.norm(dim=-1)-2.25).relu().square()
                +.009*jerk.square().sum(-1)+900.*(.095-gap).relu().square()+22.*torque.square().sum(-1)
                +.4*bias.square().sum((2,3))+100.*(force.norm(dim=-1)-2.5).relu().square().sum(2)
                +.002*force_rate.square().sum((2,3))+10.*(force_rate.norm(dim=-1)-18.).relu().square().sum(2))
        objective = seconds.sum()+((loss+shape_cost).mean(1)*seconds).sum()
        objective.backward()
        time_grad,gradient = self.solver.backward(coeff.grad.numpy())
        internal_grad = np.column_stack((gradient[:,:,:2].reshape(-1,6),gradient[:,0,3:]))
        extra = variables.grad.numpy().ravel() if self.formation is not None else []
        return objective.item(),np.r_[.12*duration*(time_grad+seconds.grad.numpy()),(internal_grad*self.scale).ravel(),extra]

    def solve(self):
        bounds = [(-2.5,2.5)]*len(self.initial)
        if self.formation is not None:
            count = len(self.duration)+1
            bounds[-3*count:] = [(-1.3,1.3),*[(float((.95-span)*10),float((1.25-span)*10)) for span in self.base[1:]]]*count
        result = minimize(self.evaluate,self.initial,jac=True,method='L-BFGS-B',
                          bounds=bounds,options={'maxiter':50,'maxcor':15})
        if self.formation is not None:
            self.profile = self.base.numpy()+result.x[-3*count:].reshape(-1,3)*.1
        return self.knots(result.x)


class Problem:
    def __init__(self, binary, route, level, mass, arms, joint, sustained=False, pace=1., connector=PROFILES['A']):
        self.speed, self.acc = LEVELS[level]
        self.connector = connector
        self.mass, self.joint = mass, joint
        self.sustained = sustained
        self.pace = pace
        self.arms = torch.as_tensor(arms, dtype=torch.float64)
        path, self.times = geometry(binary, route, self.speed)
        self.states = np.zeros((len(path),3,15))
        self.states[:,:,:3] = path
        self.states[:,0,3:] = 0.
        self.solver = Solver(binary)
        self.initial = np.r_[np.zeros_like(self.times),self.states[1:-1,1:,:3].ravel(),
                             self.states[1:-1,0,3:].ravel() if joint else []]

    def evaluate(self, vector):
        count = len(self.times)
        split = count + 6*(count-1)
        times = self.times*np.exp(vector[:count])
        self.states[1:-1,1:,:3] = vector[count:split].reshape(-1,2,3)
        if self.joint:
            self.states[1:-1,0,3:] = vector[split:].reshape(-1,12)
        coeff = self.solver.forward(times,self.states)
        polynomial = torch.tensor(coeff,requires_grad=True)
        duration = torch.tensor(times,requires_grad=True)
        local = duration[:,None,None]*torch.linspace(0.,1.,17,dtype=torch.float64)[None,:,None]
        powers = torch.arange(8,dtype=torch.float64)
        values = []
        derivative = torch.ones_like(powers)
        for order in range(5):
            values.append(((local**(powers-order).clamp_min(0)*derivative) @ polynomial).flatten(0,1))
            derivative = derivative*(powers-order)
        _,velocity,acceleration,jerk,snap = [value[:,:3] for value in values]
        speed = velocity.norm(dim=1)
        total = acceleration + acceleration.new_tensor([0.,0.,9.81])
        loss = (.00002*snap.square().sum(1) + .003*jerk.square().sum(1)
                + 40*(speed-self.speed).relu().square()+15*(acceleration.norm(dim=1)-self.acc).relu().square())
        if self.sustained:
            interior = torch.zeros_like(speed)
            interior[17:-17] = 1.
            loss = loss+interior*28*self.pace*(.97*self.speed-speed).relu().square()
        if self.joint:
            internal = values[0][:,3:].reshape(-1,4,3)
            force = internal-internal.mean(1,keepdim=True)+self.mass*total[:,None]/4
            arms = self.arms-self.arms.mean(0)
            torque = torch.linalg.cross(arms.expand_as(force),force).sum(1)
            tension = force.norm(dim=-1)
            loss = loss + 50*torque.square().sum(1)
            loss = loss + 200*((tension-self.connector.allocation_limit).relu().square()+(.2-force[:,:,2]).relu().square()).sum(1)
            preload = .22*arms/arms[:,:2].norm(dim=-1,keepdim=True)
            loss = loss + 2*(force-total[:,None]*self.mass/4-preload).square().sum((1,2))
            loss = loss + .04*values[1][:,3:].square().sum(1)
        objective = loss.mean()+.7*duration.sum()+.5*((duration/torch.from_numpy(self.times)-1)**2).mean()
        objective.backward()
        time_grad, knot_grad = self.solver.backward(polynomial.grad.numpy())
        gradient = np.r_[(time_grad+duration.grad.numpy())*times,knot_grad[:,1:,:3].ravel(),
                         knot_grad[:,0,3:].ravel() if self.joint else []]
        return objective.item(),gradient

    def solve(self):
        begin = time.monotonic()
        result = minimize(self.evaluate,self.initial,jac=True,method='L-BFGS-B',
                          bounds=[(-.25,.6)]*len(self.times)+[(None,None)]*(len(self.initial)-len(self.times)),
                          options={'maxiter':450,'ftol':1e-7,'maxcor':30})
        cost, _ = self.evaluate(result.x)
        times = self.times*np.exp(result.x[:len(self.times)])
        coeff = self.solver.forward(times,self.states)
        self.solver.send([0])
        return dict(coeff=coeff, durations=times, cost=cost, iterations=result.nit, converged=result.success,
                    elapsed=time.monotonic()-begin, knots=self.states.copy())


def turn_window_speeds(coeff, duration, centers=None):
    bounds = torch.cat((duration.new_zeros(1), duration.cumsum(0)))
    if centers is None:
        left = bounds[[2,5,10]]+.2
        right = bounds[[4,9,12]]-.2
    else:
        mid = (bounds[1:]+bounds[:-1])/2
        left = mid[[center-1 for center in centers]]+.2
        right = mid[list(centers)]-.2
    right = torch.maximum(left,right)
    fractions = torch.linspace(0.,1.,21,dtype=duration.dtype)
    clock = torch.lerp(left[:,None],right[:,None],fractions)[...,None]
    clock = clock+torch.arange(-25,26,dtype=duration.dtype)*.008
    index = torch.searchsorted(bounds[1:-1],clock)
    local = clock-bounds[index]
    powers = torch.arange(1,8,dtype=duration.dtype)
    terms = coeff[index,1:,:3]*powers[:,None]
    velocity = ((local[...,None]**(powers-1))[...,None]*terms).sum(-2)
    acceleration = ((local[...,None]**(powers[1:]-2)*(powers[1:]-1))[...,None]*terms[...,1:,:]).sum(-2)
    speed = velocity.norm(dim=-1)
    normal = torch.linalg.cross(velocity,acceleration).norm(dim=-1)/speed.clamp_min(.05)
    weights = torch.softmax(12.*normal.mean(-1),dim=-1)
    return (weights*speed.mean(-1)).sum(-1)


def tilted_frame(axis):
    vertical = torch.zeros_like(axis)
    vertical[:, 2] = 1.
    vector = torch.linalg.cross(vertical, axis)
    identity = torch.eye(3, dtype=axis.dtype).expand(len(axis), 3, 3)
    skew = torch.linalg.cross(vector[:, None, :].expand_as(identity), identity, dim=-1)
    return identity + skew + (skew @ skew) / (1. + axis[:, 2:3, None]).clamp_min(.01)


class DynamicProblem(Problem):
    def __init__(self, binary, route, level, nodes, payload, warm, basis, bank=1.09, bend_floor=0., reserve=0., lean_ratio=0.,
                 connector=PROFILES['A'], payload_mass=.2):
        from .net_dynamics import CORNERS, MASS, INCIDENCE
        self.mass = .4 if payload is None else round(.4+payload_mass,6)
        self.bank = bank if (payload is not None or route in ('spatial','figure-eight')) and level>=1 else 1.
        self.circle = route=='paper-circle'
        self.eight = route=='figure-eight'
        self.projected = (payload is not None and (level>=2 or self.eight)) or (self.eight and connector==PROFILES['D'])
        self.spatial = route=='spatial'
        self.bend_floor = bend_floor
        self.reserve = reserve
        self.corner_margin = 0.
        self.bridge_corridor = False
        self.lean_ratio = lean_ratio
        self.payload_corridor = False
        self.tracking_margin = False
        self.corridor_margin = 0.
        self.window_target = False
        self.bank_smoothing = False
        shape = nodes - nodes.mean(0)
        super().__init__(binary, route, level, self.mass, shape[CORNERS], True, connector=connector)
        curve = route_curve(binary,route,self.speed)
        samples = np.concatenate([np.linspace(start,end,16,endpoint=False) for start,end in zip(curve.x,curve.x[1:])])
        samples = np.r_[samples,curve.x[-1]]
        self.guide = torch.from_numpy(curve(samples))
        self.tangent = torch.nn.functional.normalize(torch.from_numpy(curve(samples,1)),dim=-1)
        if self.spatial:
            dense = curve(np.linspace(0.,curve.x[-1],1025))
            self.corridor = torch.from_numpy(dense)
        self.shape = torch.tensor(shape,dtype=torch.float64)
        self.weights = torch.tensor(MASS,dtype=torch.float64)
        self.incidence = torch.tensor(INCIDENCE,dtype=torch.float64)
        self.basis = torch.tensor(basis,dtype=torch.float64)
        if payload is not None:
            self.shape = torch.cat((self.shape,torch.tensor(payload,dtype=torch.float64).reshape(1,3)))
            self.weights = torch.cat((self.weights,self.weights.new_tensor([payload_mass])))
        self.states[:] = warm['knots']
        self.initial = np.r_[np.log(warm['durations']/self.times), self.states[1:-1,1:,:3].ravel(),
                             self.states[1:-1,0,3:].ravel(),np.zeros((len(self.times)-1)*basis.shape[1])]
        self.penalty = 20.
        self.dual = 0.

    def evaluate(self, vector):
        count = len(self.times)
        split = count + 6*(count-1)
        times = self.times*np.exp(vector[:count])
        self.states[1:-1,1:,:3] = vector[count:split].reshape(-1,2,3)
        boundary = split + 12*(count-1)
        self.states[1:-1,0,3:] = vector[split:boundary].reshape(-1,12)
        modal = torch.tensor(vector[boundary:].reshape(count-1,-1),requires_grad=True)
        coeff = torch.tensor(self.solver.forward(times,self.states),requires_grad=True)
        duration = torch.tensor(times,requires_grad=True)
        phase = torch.linspace(0.,1.,17,dtype=torch.float64)[None,:,None]
        local = duration[:,None,None]*phase
        powers = torch.arange(8,dtype=torch.float64)
        values = []
        derivative = torch.ones_like(powers)
        for order in range(5):
            value = local**(powers-order).clamp_min(0)*derivative @ coeff
            values.append(torch.cat((value[:,:-1].flatten(0,1),value[-1,-1:])))
            derivative = derivative*(powers-order)
        grid = torch.cat((duration.new_zeros(1),(duration/16).repeat_interleave(16).cumsum(0)))
        def rate(field):
            return torch.gradient(field,spacing=(grid,),dim=0,edge_order=2)[0]
        position,velocity,acceleration,jerk,snap = [value[:,:3] for value in values]
        gravity = position.new_tensor([0.,0.,9.81])
        total = gravity + acceleration
        banking = total*total.new_tensor([self.bank,self.bank,1.])
        axis = torch.nn.functional.normalize(banking,dim=-1)
        frame = tilted_frame(axis)
        knots = torch.nn.functional.pad(modal,(0,0,1,1))
        blend = phase[:,:-1]**3*(10-15*phase[:,:-1]+6*phase[:,:-1]**2)
        amplitude = torch.lerp(knots[:-1,None],knots[1:,None],blend).flatten(0,1)
        deformation = (torch.cat((amplitude,knots[-1:])) @ self.basis.T).reshape(-1,36,3)*.001
        deformation = deformation-deformation.mean(1,keepdim=True)
        body = self.shape[:36] + deformation
        if self.mass>.4:
            body = torch.cat((body,self.shape[None,36:].expand(len(body),1,3)),1)
        coordinates = body @ frame
        mean = (coordinates*self.weights[None,:,None]).sum(1)/self.mass
        arms = coordinates-mean[:,None]
        momentum = (self.weights[None,:,None]*torch.linalg.cross(arms,rate(arms))).sum(1)
        internal = values[0][:,3:].reshape(-1,4,3)
        force = internal-internal.mean(1,keepdim=True)+self.mass*(total+rate(rate(mean)))[:,None]/4
        lever = arms[:,[0,5,30,35]]
        moment = torch.linalg.cross(lever,force).sum(1)-rate(momentum)
        if self.projected:
            centered = lever-lever.mean(1,keepdim=True)
            gram = torch.eye(3,dtype=coeff.dtype)*centered.square().sum((1,2))[:,None,None]-centered.transpose(1,2)@centered
            correction = torch.linalg.solve(gram,-moment[...,None]).squeeze(-1)
            force = force+torch.linalg.cross(correction[:,None],centered)
            moment = torch.linalg.cross(lever,force).sum(1)-rate(momentum)
        edges = self.incidence @ coordinates[:,:36]
        directions = torch.nn.functional.normalize(edges,dim=-1)
        stretch = edges.norm(dim=-1)-.25
        tension_edge = (80.*stretch+.2*(directions*rate(edges)).sum(-1)).relu()*(stretch>0.)
        required = (rate(rate(coordinates))+total[:,None])*self.weights[None,:,None]
        mismatch = required[:,:36]+self.incidence.T @ (directions*tension_edge[...,None])
        mismatch[:,[0,5,30,35]] -= force
        if self.mass>.4:
            support = required[:,36]
            mismatch[:,[14,15,20,21]] += support[:,None]/4.
        modes = ((mismatch @ frame.transpose(1,2)).flatten(1) @ self.basis)/self.basis.norm(dim=0)
        extension = force/self.connector.stiffness
        tips = position[:,None]+lever+mean[:,None]+extension
        tip_drive = rate(rate(tips))+gravity
        cable = torch.nn.functional.normalize(force+.06*tip_drive,dim=-1)
        carriers = tips+.915*cable+position.new_tensor([0.,0.,.06])
        drone_acc = rate(rate(carriers))
        thrust = 2.*(drone_acc+gravity)+force+.06*(tip_drive+drone_acc+gravity)
        speed = velocity.norm(dim=1)
        tension = force.norm(dim=-1)
        speed_floor = (.93*self.speed-speed[16:-16]).relu().square().mean()
        if self.circle:
            bends = torch.cat((speed[32:65],speed[80:145],speed[160:193]))
            speed_floor = speed_floor+24.*(.97*self.speed-bends).relu().square().mean()
        if self.eight:
            bends = torch.stack([speed[center-10:center+11] for center in (48,144,240,336)])
            targets = bends.new_tensor([.96,.89,.92,.89])*self.speed
            speed_floor = speed_floor+16.*(targets-bends.mean(1)).relu().square().mean()
        if self.spatial:
            bends = torch.cat([speed[center-6:center+7] for center in (32,48,64)])
            speed_floor = speed_floor+20.*(.97*self.speed-bends).relu().square().mean()
            if self.mass<.5:
                speed_floor += 12.*(.91*self.speed-speed[46:51]).relu().square().mean()
        if self.bend_floor:
            if self.circle:
                speed_floor += 105.*(self.bend_floor-bends).relu().square().mean()
                if self.window_target:
                    averages = turn_window_speeds(coeff,duration)
                    speed_floor += 240.*(self.bend_floor-averages).relu().square().mean()
            elif self.window_target:
                averages = turn_window_speeds(coeff,duration,(2,3,4) if self.spatial else (3,9,15,21))
                speed_floor += 240.*(self.bend_floor-averages).relu().square().mean()
            else:
                centers = (32,48,64) if self.spatial else (48,144,240,336)
                radius = 2 if self.spatial else 9
                averages = torch.stack([speed[center-radius:center+radius+1].mean() for center in centers])
                speed_floor += 55.*(self.bend_floor-averages).relu().square().mean()
        loss = .00002*snap.square().sum(1)+.003*jerk.square().sum(1)
        if self.lean_ratio:
            excess = total[:,:2].norm(dim=1)-self.lean_ratio*total[:,2]
            loss += 450.*excess.relu().square()
        deviation = position-self.guide
        lateral = deviation-(deviation*self.tangent).sum(1,keepdim=True)*self.tangent
        loss += 35.*lateral.square().sum(1)
        if self.bridge_corridor:
            if self.payload_corridor:
                offset = (.012*velocity+.008*acceleration)*position.new_tensor([1.,1.,0.])
                paths = torch.stack((position,position-offset,position-offset+coordinates[:,36]+position.new_tensor([0.,0.,.187])))
                segments = paths[:,1:].reshape(3,-1,16,3)-paths[:,:-1].reshape(3,-1,16,3)
                gap = self.guide[:-1].reshape(1,-1,16,1,3)-paths[:,:-1].reshape(3,-1,1,16,3)
                segments = segments[:,:,None]
                fraction = ((gap*segments).sum(-1)/segments.square().sum(-1).clamp_min(1e-10)).clamp(0.,1.)
                distance = (gap-segments*fraction[...,None]).norm(dim=-1).amin(-1)
                loss += 60000.*(distance-.16).relu().square().mean()
            else:
                for start in (64,144):
                    bridge = position[start:start+17]
                    segment = bridge[1:]-bridge[:-1]
                    offset = self.guide[start:start+17,None]-bridge[:-1]
                    fraction = ((offset*segment).sum(2)/segment.square().sum(1).clamp_min(1e-10)).clamp(0.,1.)
                    distance = (offset-segment*fraction[...,None]).norm(dim=2).amin(1)
                    loss += 40000.*(distance-.20).relu().square().mean()
        if self.spatial:
            def corridor_gap(path):
                segment = path[1:]-path[:-1]
                offset = self.corridor[:,None]-path[:-1]
                fraction = ((offset*segment).sum(2)/segment.square().sum(1)).clamp(0.,1.)
                return (offset-segment*fraction[...,None]).norm(dim=2).amin(1)
            if self.bank_smoothing:
                loss += 450.*(speed-4.2).relu().square()+2.*rate(rate(axis)).square().sum(1)
            loss += 18000.*(corridor_gap(position)-.22+self.corridor_margin).relu().square().mean()
            if self.payload_corridor:
                payload_path = position+coordinates[:,36]+position.new_tensor([0.,0.,.187])
                if self.tracking_margin:
                    offset = (.012*velocity+.008*acceleration)*position.new_tensor([1.,1.,0.])
                    payload_path = payload_path-offset
                    loss += 18000.*(corridor_gap(position-offset)-.22+self.corridor_margin).relu().square().mean()
                loss += 85000.*(corridor_gap(payload_path)-.235+self.corridor_margin).relu().square().mean()
            loss += 800.*deformation.square().sum((1,2))
            if self.mass<.5:
                loss += 120.*(acceleration.norm(dim=1)-8.).relu().square()
        loss += 40*(speed-self.speed).relu().square()+15*(acceleration.norm(dim=1)-self.acc).relu().square()
        loss += .002*drone_acc.square().sum((1,2)) + .02*rate(force).square().sum((1,2))
        if self.eight:
            loss += .01*rate(rate(cable)).square().sum((1,2)) + 800.*deformation.square().sum((1,2))
            if self.bank_smoothing:
                loss += 2.*rate(rate(axis)).square().sum(1)+12.*(rate(axis).norm(dim=1)-1.4).relu().square()
            if self.mass<.5:
                loss += 80.*(acceleration.norm(dim=1)-8.9).relu().square()
        loss += 3.*modes.square().sum(1)
        if self.circle:
            loss += 90.*(position[:,2]-3.2).square()+6.*acceleration[:,2].square()
        limit = self.connector.allocation_limit
        if self.circle or self.mass>.4:
            loss += 300.*(tension-(limit-.04)).relu().square().sum(1)
        if self.mass>.4:
            if self.projected:
                loss += 18000.*(tension-(limit-.05)).relu().square().sum(1)
                if self.reserve:
                    common = force.mean(1).norm(dim=1)
                    loss += 80000.*(common-limit+self.reserve).relu().square()
            normal_load = (axis*support).sum(1)
            shear = (support-normal_load[:,None]*axis).norm(dim=-1)
            loss += 100.*((shear-.55*normal_load).relu().square()+(.10-normal_load).relu().square())
        loss += 2.*(force-force.mean(1,keepdim=True)-.22*torch.nn.functional.normalize(lever,dim=-1)).square().sum((1,2))
        residual = torch.cat((moment,8.*(tension-(limit-.01)+self.corner_margin).relu(),(.2-force[:,:,2]).relu(),
                              (thrust.norm(dim=-1)-.85*56.1795).relu(),(rate(cable).norm(dim=-1)-6.).relu(),
                              (rate(tension).abs()-18.).relu()),1)
        self.residual = residual.detach().numpy()
        lagrange = torch.as_tensor(self.dual,dtype=coeff.dtype)*residual+.5*self.penalty*residual.square()
        rest = .005*snap[[0,-1]].square().sum()
        if self.eight:
            rest += 3.*acceleration[[4,-5]].square().sum()
        objective = loss.mean()+lagrange.sum(1).mean()+.7*duration.sum()+28.*speed_floor+rest
        objective.backward()
        time_grad, knot_grad = self.solver.backward(coeff.grad.numpy())
        gradient = np.r_[(time_grad+duration.grad.numpy())*times,knot_grad[:,1:,:3].ravel(), knot_grad[:,0,3:].ravel(),modal.grad.numpy().ravel()]
        return objective.item(),gradient

    def solve(self, modal_scale=1.):
        begin = time.monotonic()
        scale = np.ones_like(self.initial)
        scale[len(self.times)+18*(len(self.times)-1):] = modal_scale
        vector = self.initial/scale
        def objective(point):
            cost,gradient = self.evaluate(point*scale)
            return cost,gradient*scale
        history = []
        for iteration in range(11 if self.projected else 7):
            result = minimize(objective,vector,jac=True,method='L-BFGS-B',
                              bounds=[(-.25,.6)]*len(self.times)+[(None,None)]*(len(vector)-len(self.times)),
                              options={'maxiter':4000,'ftol':1e-10 if iteration>=7 else 1e-7,'maxcor':40,'maxls':45})
            vector = result.x
            cost,_ = objective(vector)
            residual = abs(self.residual).max(0)
            history.append([result.nit,int(result.success),cost,residual[:3].max(),residual[3:7].max(),residual[7:].max()])
            if result.success and residual[:3].max()<=.1 and residual[3:].max()<=1e-6:
                break
            self.dual = self.dual+self.penalty*self.residual
            self.penalty *= 10.
        vector *= scale
        times = self.times*np.exp(vector[:len(self.times)])
        coeff = self.solver.forward(times,self.states)
        self.solver.send([0])
        return dict(coeff=coeff,durations=times,cost=cost,iterations=sum(row[0] for row in history),
                    converged=bool(result.success and residual[:3].max()<=.1 and residual[3:].max()<=1e-6),
                    elapsed=time.monotonic()-begin,knots=self.states.copy(),history=np.array(history),
                    modal=vector[len(self.times)+18*(len(self.times)-1):].reshape(len(self.times)-1,-1),
                    basis=self.basis.numpy(),shape=self.shape.numpy(),weights=self.weights.numpy())
