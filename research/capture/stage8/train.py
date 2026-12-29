"""Train one common policy, rebuilding true object geometry for every batch."""

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from omni_drones.learning.transport_residual import TransportResidual, features
from research.common.runtime import read,write
from research.capture.stage7.score import segment
from .run import projected


def reward(trace,samples,plan,row,count):
    horizon = min(len(trace),plan['horizon'])
    trace = trace[:horizon]
    local = projected(samples[:4*horizon],plan['frame'])
    support,_,_,eligible = segment(local,2)
    valid = np.arange(count)*2+375<horizon
    failures = trace[:,26:36].any(1)
    severe = local[:,19:22].reshape(horizon,-1).any(1)
    onset = np.flatnonzero(local[:,5])
    capture = np.flatnonzero(eligible)
    after = np.maximum.accumulate(eligible)
    low = (after & ~support).reshape(horizon,4).any(1)
    reached = eligible.reshape(horizon,4)[:,-1]
    error = np.linalg.norm(trace[:,:3]-plan['reference'][1:horizon+1,0],axis=-1)
    slide = np.linalg.norm(trace[:,6:9]-trace[:,:3]+[0.,0.,.187],axis=1)
    effort = np.mean(trace[:,49:61]**2,axis=1)
    change = np.mean(np.diff(trace[:,49:61],axis=0,prepend=0.)**2,axis=1)
    tip = trace[:,15:19]
    peak = np.linalg.norm(local[:,:3],axis=1).reshape(horizon,4).max(1)
    dense = (.65*np.exp(-3*error)+reached*(.65+.6*np.exp(-5*slide))-.1*effort-2*change
             -.35*np.std(tip,axis=1)*20.-2*np.maximum(0.,tip.max(1)-.095)*40.-.04*peak)
    values = dense*.008
    if len(onset) and row['high_speed']:
        values[onset[0]//4] += 5.
    if len(capture):
        values[capture[0]//4] += 15.
    if low.any():
        values[np.argmax(low)] -= 20.
    if plan['turns']:
        for index,(speed,accel) in zip(plan['turns']['windows'],row['windows']):
            if speed>=3.15 and accel>=4.41:
                values[index+50] += 5.
    values[-1] += 30.*row['actual']+40.*row['passed']
    if failures.any() or severe.any():
        stop = np.argmax(failures | severe)
        values[stop] -= 80. if severe[stop] else 50.
        values[stop+1:] = 0.
        valid &= np.arange(count)*2+375<=stop
    labels = np.stack((low,tip.max(1)>.12,severe),1)
    result = np.zeros((count,2,4),np.float32)
    length = max(0,horizon-375)
    result.reshape(-1,4)[:length] = np.column_stack((values,labels))[375:]
    return result[:,:,0].sum(1),result[:,:,1:].any(1),valid


class Rollout:
    def __init__(self,args,cases,plans,device):
        self.args,self.plans,self.device = args,plans,device
        torch.manual_seed(args.seed)
        self.network = TransportResidual().to(device)
        self.optimizer = self.network.optimizer() if args.train else None
        self.steps = self.batches = 0
        if args.checkpoint:
            saved = torch.load(args.checkpoint,map_location=device)
            if saved['method']!=args.method or (args.train and saved['seed']!=args.seed):
                raise ValueError('Checkpoint mismatch')
            self.network.load_state_dict(saved['network'])
            self.steps,self.batches = saved['steps'],saved['batches']
            if args.train:
                if not args.probe and saved.get('control',{})!=args.control:
                    resume = read(args.output/'resume.json')
                    if (resume['steps']!=self.steps or resume['batches']!=self.batches
                            or read(args.output.parent/'control.json')!=args.control):
                        raise ValueError('Controller change requires a new continuation directory')
                self.optimizer.load_state_dict(saved['optimizer'])
                torch.set_rng_state(saved['rng'].cpu())
                torch.cuda.set_rng_state(saved['gpu'].cpu())
        self.records,self.states,self.hidden = [],[],None
        self.horizons = torch.tensor([plan['horizon'] for plan in plans],device=device)

    def act(self,observer,controller,rotation,omega,position,velocity):
        obs = features(observer,controller,rotation,omega,position,velocity)
        if self.args.train and len(self.records)%64==0:
            self.states.append(self.hidden)
        dist,value,_,self.hidden = self.network(obs[None],self.hidden)
        if self.args.probe and len(obs)!=self.args.probe_count:
            noise = torch.randn((1,self.args.probe_count,12),device=self.device)
            raw = dist.mean+dist.stddev*noise.repeat(1,len(obs)//self.args.probe_count,1)
        else:
            raw = dist.sample() if self.args.train else dist.mean
        if self.args.train:
            self.records.append((obs,raw[0],dist.log_prob(raw)[0].sum(-1),value[0]))
        ended = observer.tick>self.horizons
        self.hidden = self.hidden.masked_fill(ended[None,:,None],0.)
        return raw[0].tanh().view(-1,4,3).masked_fill(ended[:,None,None],0.)

    def finish(self,data,raw,rows,folder):
        values = [reward(data[:,slot],raw[:,slot],self.plans[slot],row,len(self.records)) for slot,row in enumerate(rows)]
        rewards,events,valid = [torch.as_tensor(np.stack(field,1),device=self.device) for field in zip(*values)]
        if not valid.any():
            raise RuntimeError('No valid decision steps')
        before = self.network.actor.weight.detach().clone()
        losses = self.network.update(self.optimizer,self.records,self.states,rewards,events,valid)
        change = float((before-self.network.actor.weight).norm())
        if not 0.<change<np.inf:
            raise RuntimeError('Actor did not update')
        self.steps += int(valid.sum())
        self.batches += 1
        summary = dict(seed=self.args.seed,method=self.args.method,steps=self.steps,batches=self.batches,
                       losses=losses,actor_change=change,added=int(valid.sum()),mean_return=float(rewards.sum(0).mean()))
        summary.update(route=self.args.route,control=self.args.control)
        summary['groups'] = {str(group):[sum(row[key] for row in rows if row['group']==group)
                                        for key in ('captured','arrived','actual','passed')]
                             for group in range(-1,9)}
        write(folder/'update.json',summary)
        temporary = self.args.output/'pending.pt'
        torch.save(dict(summary,network=self.network.state_dict(),optimizer=self.optimizer.state_dict(),
                        rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()),temporary)
        temporary.replace(self.args.output/'latest.pt')
        print('UPDATE',summary,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--method',choices=['R1','R2'],required=True)
    parser.add_argument('--steps',type=int,required=True)
    parser.add_argument('--control',type=Path)
    parser.add_argument('--seed',type=int,default=13201)
    parser.add_argument('--count',type=int,default=72)
    args = parser.parse_args()
    root = args.output/f'{args.method}-{args.seed}'
    root.mkdir(exist_ok=True,parents=True)
    checkpoint = root/'latest.pt'
    routes = ['line','paper-circle','spatial','figure-eight','paper-circle','line','spatial','figure-eight',
              'paper-circle','figure-eight','line','spatial','paper-circle','figure-eight','spatial',
              'paper-circle','line','spatial','figure-eight','paper-circle']
    while True:
        saved = torch.load(checkpoint,map_location='cpu') if checkpoint.exists() else dict(steps=0,batches=0)
        if saved['steps']>=args.steps:
            return
        batch = saved['batches']
        base = 100000000+(args.seed-13201)*10000000+batch*1000
        command = [sys.executable,'-u','-m','research.capture.stage8.run','--train','--method',args.method,
                   '--output',str(root),'--base',str(base),'--count',str(args.count),'--seed',str(args.seed),
                   '--index',str(batch*args.count),'--route',routes[batch%len(routes)]]
        if checkpoint.exists():
            command.extend(['--checkpoint',str(checkpoint)])
        if args.control:
            command.extend(['--control',str(args.control)])
        print('BATCH',batch,command,flush=True)
        with (root/f'batch-{batch:04d}.log').open('a') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        updated = torch.load(checkpoint,map_location='cpu')
        if updated['steps']<=saved['steps']:
            raise RuntimeError('No valid new steps')
        print('TRAIN',updated['steps'],updated['losses'],flush=True)


if __name__=='__main__':
    main()
