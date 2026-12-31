"""Causal load-aware local MINCO updates; never wait in a control tick."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

from omni_drones.planning.net_minco import Solver
from research.capture.stage7.reference import DT,curve
from research.capture.stage8.plans import BINARY


WINDOW = 63


def inside_corridor(plan,switch,delta):
    if 'forest_margin' not in plan:
        return True
    start = max(0,plan['forest_bridge']-switch)
    if np.linalg.norm(delta[start:,0,:2],axis=1).max(initial=0.)<plan['forest_margin']:
        return True
    if 'forest_check' not in plan:
        return False
    from .splice import clearance
    section = slice(switch,switch+len(delta))
    centers = plan['reference'][section,0,:2]+delta[:,0,:2]
    return clearance(plan['forest_check'],centers,plan['forest_heading'][section],plan['forest_spans'][section])>0.


def local_update(requested,path,mass,offset,error,velocity,arms):
    duration = 500
    knots = np.zeros((5,3,15))
    bias = np.clip(.23*error+.09*velocity,-.09,.09)
    bias[:2] -= np.clip(offset*.12,-.04,.04)
    knots[1,0,:3] = bias
    knots[2,0,:3] = .4*bias-(mass-.2)*.18*path[250,2]
    knots[3,0,:3] = -.05*velocity.clip(-.6,.6)
    balance = (arms-arms.mean(0))@offset
    balance -= balance.mean()
    knots[1:4,0,5::3] = (mass*9.81*balance).clip(-.18,.18)
    solver = Solver(BINARY)
    try:
        correction = curve(solver,np.arange(5.),knots,np.arange(duration+1)*DT)
    finally:
        solver.close()
    delta = correction[:,:,:3]
    new = path+delta
    prior = np.repeat((new[:,2]+[0.,0.,9.81])[:,None,:],4,1)*.15
    prior += correction[:,0,3:].reshape(-1,4,3)
    finite = np.isfinite(correction).all()
    safe = finite and np.linalg.norm(prior,axis=2).max()*(.4+mass)/.6<=2.5
    safe &= np.linalg.norm(new[:,2],axis=1).max()<5.5 and np.linalg.norm(new[:,1],axis=1).max()<5.5
    safe &= np.linalg.norm(delta[:,0],axis=1).max()<.18 and np.abs(np.diff(prior,axis=0)).max()<18*DT
    return (perf_counter()-requested)*1000.,bool(safe),delta,prior


class Replanner:
    def __init__(self,plans):
        self.pool = ThreadPoolExecutor(3)
        self.plans = plans
        self.pending = {}
        self.events = [dict(status='no_handover') for _ in plans]
        self.schedule = {}
        for slot,plan in enumerate(plans):
            if plan.get('joint'):
                self.events[slot] = dict(status='joint_reference')
                continue
            tick = round((plan['mid']+4.35)/DT)
            if plan.get('turns',{}).get('rejected',False) or tick+WINDOW+501>plan.get('horizon',np.inf)+1:
                continue
            self.schedule.setdefault(tick,[]).append(slot)

    def step(self,tick,observer,command,path,force):
        for slot in self.schedule.get(tick,[]):
            if not bool(observer.ready[slot] and not observer.lost[slot]):
                continue
            mass = float(observer.estimate[slot])
            if not .0999<=mass<=.3001:
                continue
            offset = observer.offset[slot].detach().cpu().numpy().copy()
            arms = observer.corners[slot,:,:2].cpu().numpy().copy()
            error = (observer.center[slot]-path[tick,slot,0]).cpu().numpy()
            velocity = (observer.velocity[slot]-path[tick,slot,1]).cpu().numpy()
            switch = tick+WINDOW
            source = self.plans[slot]['reference'][switch:switch+501].copy()
            self.events[slot] = dict(status='pending',request=tick,switch=switch,mass=mass,offset=offset.tolist())
            self.pending[slot] = self.pool.submit(local_update,perf_counter(),source,mass,offset,error,velocity,arms)
        for slot,future in list(self.pending.items()):
            event = self.events[slot]
            switch = event['switch']
            if not future.done() and tick<switch-40:
                continue
            del self.pending[slot]
            if not future.done():
                event.update(status='timeout')
                future.cancel()
                continue
            elapsed,safe,delta,prior = future.result()
            event.update(elapsed_ms=elapsed)
            if elapsed>500. or tick>switch-40:
                event.update(status='timeout')
            elif not safe:
                event.update(status='unsafe')
            elif not inside_corridor(self.plans[slot],switch,delta):
                event.update(status='corridor_guard')
            else:
                section = slice(switch,switch+len(delta))
                change = torch.as_tensor(delta,device=path.device,dtype=path.dtype)
                path[section,slot] += change
                command[section,slot] += change[:,:,None]
                force[section,slot] = force.new_tensor(prior)
                self.plans[slot]['reference'][section] += delta
                event.update(status='accepted',published=tick)

    def close(self):
        self.pool.shutdown(wait=False,cancel_futures=True)
