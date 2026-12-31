"""Isaac Sim bridge for sensing, tracked local flight and independent scoring."""

import argparse
from pathlib import Path
import shutil

import numpy as np
from omegaconf import open_dict

from omni_drones import init_simulation_app
from research.capture.stage7.reference import smooth,derivatives
from research.common.runtime import evaluation_config,read,write
from .calibrate import fly
from .lidar import Scanner
from .rolling import Navigator,DT,Solver,BINARY,norm,at
from .agile import AgileNavigator,projected_half,margin
from .splice import rotated
from .woodland import FlightLog,worlds


class Flight(FlightLog):
    panel = None

    def __init__(self,args,cases,forests,refs=None,plans=None):
        self.folder = args.output
        self.plans,self.refs = plans,refs
        self.solver = Solver(BINARY)
        self.sensors,self.pilots,self.pending = [],[],{}
        self.positions = []
        self.flying = plans is not None and args.flying_join
        self.base = {}
        self.known = args.policy in ('B0','B3')
        for slot,case in enumerate(cases):
            if plans:
                result = plans[slot]
                entry = result['forest_entry']
                start,yaw = result['reference'][-1,0].copy(),result['forest_yaw']
                if self.flying:
                    yaw = round(yaw/(np.pi/2))*np.pi/2
                ticks = len(result['reference'])-1
            else:
                entry,start,yaw,ticks = 625,case['start'],case['yaw'],len(refs[slot][0])-1
            navigator = AgileNavigator if getattr(args,'agile',None) else Navigator
            pilot = navigator(self.solver,start,yaw,case['goal'],ticks,entry,args.policy in ('B2','B3'))
            if isinstance(pilot,AgileNavigator):
                pilot.cruise = args.agile
            pilot.detour = getattr(args,'detour',False)
            if self.known:
                pilot.world.reveal(forests[slot])
            self.pilots.append(pilot)
            self.sensors.append(Scanner(forests[slot],case['id']))

    def capture_base(self,slot,tick,path,drive,prior):
        pilot = self.pilots[slot]
        plan = self.plans[slot]
        count = len(pilot.path)
        base,command,force = (values[:count,slot].cpu().numpy().copy() for values in (path,drive,prior))
        begin = tick+pilot.lead
        yaw = plan['forest_yaw']
        change = pilot.heading[begin]-yaw
        duration = max(2.8,1.875*abs(change)/.45)
        clock = (np.arange(begin,count)-begin)*DT
        angles = yaw+change*smooth(clock/duration)
        arms = rotated(angles,pilot.span[begin:])
        command[begin:,:,:,:2] += derivatives(arms-arms[0])
        self.base[slot] = base,command,force,begin+round(duration/DT)
        pilot.align_until = begin+round(duration/DT)+32

    def publish(self,slot,packet,path,drive,heading,prior):
        pilot = self.pilots[slot]
        switch,commands,forces = packet
        indices = np.arange(len(pilot.path)-switch).clip(max=len(commands)-1)
        section = pilot.path[switch:].copy()
        if self.plans:
            plan = self.plans[slot]
            if self.flying:
                base,command,force,_ = self.base[slot]
                section += base[switch:]
                section[:,0] -= pilot.start
                commands = commands[indices]+command[switch:]
                forces = forces[indices]+force[switch:]-np.array([0.,0.,.15*9.81])
                indices = slice(None)
            else:
                commands[:,0] += plan['command'][pilot.entry,0]
            plan['reference'][switch:] = section
            plan['command'][switch:] = commands[indices]
            plan['force'][switch:] = forces[indices]
        else:
            ref = self.refs[slot]
            section[:,0] -= pilot.start
            ref[0][switch:] = section
            ref[1][switch:] = commands[indices]
            ref[3][switch:] = pilot.heading[switch:]
            ref[4][switch:] = forces[indices]
            ref[5][switch:] = pilot.span[switch:]
            heading[switch:,slot] = heading.new_tensor(pilot.heading[switch:])
            commands[:,0,:,2] += .09
        for tensor,values in ((path,section),(drive,commands),(prior,forces)):
            amount = min(len(values),len(tensor)-switch)
            tensor[switch:switch+amount,slot] = tensor.new_tensor(values[:amount])
            tensor[switch+amount:,slot] = tensor.new_tensor(values[-1])

    def step(self,tick,env,observer,path,drive,heading,prior,camera):
        self.positions.append(env.drone.get_state()[...,:3].clone())
        scan = int(tick*DT*10)>int((tick-1)*DT*10)
        if scan and not self.known:
            positions = self.positions[-1].cpu().numpy()
            estimated = (observer.position+DT*observer.imu_velocity).cpu().numpy()
        for slot,pilot in enumerate(self.pilots):
            if self.plans and self.plans[slot]['turns'].get('rejected'):
                continue
            if scan and not self.known:
                packet = self.sensors[slot].scan((tick-1)*DT,positions[slot])
                packet.origins = estimated[slot].copy()
                self.pending[slot] = tick+7,packet
            if slot in self.pending and tick>=self.pending[slot][0]:
                pilot.ingest(self.pending.pop(slot)[1])
                if camera:
                    points = pilot.world.points[::5]
                    camera.echoes = path.new_tensor(np.column_stack((points,np.full(len(points),3.75))))+env.envs_positions[slot]
            if camera and tick==1:
                camera.destination = path.new_tensor(pilot.goal)+env.envs_positions[slot]
            if camera and tick%4==0:
                camera.event_status = f'{pilot.status} | span cmd {pilot.span[tick,0]:.2f} m'
            if tick<pilot.entry or (tick-pilot.entry)%pilot.interval or tick+190>=len(pilot.path) or pilot.arrival:
                continue
            if self.plans and (not observer.ready[slot] or observer.lost[slot]):
                continue
            reference = path[tick,slot,0,:2].cpu().numpy() if self.plans else pilot.path[tick,0,:2]
            pilot.tracking = norm(observer.center[slot,:2].cpu().numpy()-reference)
            if pilot.tracking>.40:
                pilot.status = 'tracking_guard'
                continue
            mass = float(observer.mass[slot].clamp(.1,.3))
            offset = observer.offset[slot].cpu().numpy()
            initial = self.flying and slot not in self.base
            joining = self.flying and (initial or tick<pilot.entry+550)
            if initial:
                self.capture_base(slot,tick,path,drive,prior)
            agile = isinstance(pilot,AgileNavigator)
            if agile:
                pilot.sway = min(1.,float(observer.rate[slot].norm())+.8*norm(offset))
            if joining or agile:
                saved = pilot.path.copy(),pilot.span.copy(),pilot.stop,pilot.last_resize,pilot.heading.copy()
            pilot.bridge = joining and pilot.detour and pilot.stop==pilot.entry
            packet = pilot.update(tick,mass,offset)
            if agile and packet and pilot.events[-1]['ms']>pilot.lead*DT*1000.:
                pilot.path,pilot.span,pilot.stop,pilot.last_resize,pilot.heading = saved
                pilot.status = 'deadline'
                pilot.events[-1].update(mode=pilot.status,stop=pilot.stop,endpoint=pilot.path[pilot.stop,0].tolist())
                packet = None
            if joining and packet:
                switch = packet[0]
                base,_,_,aligned = self.base[slot]
                window = slice(switch,max(aligned,pilot.entry+600))
                forecast = pilot.path[window]+base[window]
                forecast[:,0] -= pilot.start
                safe = pilot.world.clearances()[1]
                half = projected_half(pilot.span[window],pilot.heading[window])+.015
                half[:max(0,aligned-switch)] = 1.34
                if (margin(safe,forecast[:,0,:2],half)<0.).any() or norm(forecast[:,2]).max()>4.5:
                    pilot.status = 'keep_braking'
                    pilot.path,pilot.span,pilot.stop,pilot.last_resize,pilot.heading = saved
                    pilot.events[-1].update(mode=pilot.status,stop=pilot.stop,endpoint=pilot.path[pilot.stop,0].tolist())
                    packet = None
            if packet:
                self.publish(slot,packet,path,drive,heading,prior)
            elif initial:
                self.base.pop(slot)
                pilot.align_until = 0
            if camera:
                camera.route = path[tick::8,slot,0]+env.envs_positions[slot]
                if not self.plans:
                    camera.route += env.start[slot]
            if len(pilot.events)%10==1:
                print('LIDAR',slot,tick,pilot.status,np.round(pilot.path[tick,0],2),pilot.stop,flush=True)

    def close(self):
        self.solver.close()
        super().close()


def stationary(case,ticks):
    clock = np.arange(ticks+1)
    command = np.zeros((ticks+1,3,4,3))
    prior = np.zeros_like(command[:,0])
    prior[:,:,2] = .15*9.81
    return (np.zeros((ticks+1,3,3)),command,clock>=625,np.full(len(clock),case['yaw']),
            prior,np.full((len(clock),2),1.25))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--base',type=int,required=True)
    parser.add_argument('--terrain',choices=['natural','narrow','blocked','slalom'],required=True)
    parser.add_argument('--agile',type=float)
    parser.add_argument('--policy',choices=['B0','B1','B2','B3'],default='B2')
    parser.add_argument('--detour',action='store_true')
    parser.add_argument('--count',type=int,default=1)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--seconds',type=float,default=60.)
    parser.add_argument('--ms',type=int,choices=[1,2],default=2)
    parser.add_argument('--video',action='store_true')
    args = parser.parse_args()
    if args.agile is not None and (not 1.3<=args.agile<=3.5 or args.policy not in ('B2','B3')):
        parser.error('Use adaptive lidar missions at 1.3 to 3.5 m/s')
    if args.count<1 or args.video and args.count!=1 or args.seconds<10.:
        parser.error('Use at least one case, 10 seconds or longer and one case per recording')
    args.output.mkdir(parents=True)
    if shutil.disk_usage(args.output).free<30*1024**3:
        raise RuntimeError('Disk limit')
    write(args.output/'config.json',dict(vars(args),output=str(args.output)))
    cases,forests = worlds(args,False)
    write(args.output/'scenes.json',cases)
    ticks = round(args.seconds/DT)
    refs = [stationary(case,ticks) for case in cases]
    cfg = evaluation_config(len(cases),args.video,'NetTransport',['task.mode=loaded',f'task.sim.dt={args.ms/1000}'])
    if args.video:
        cfg.viewer.resolution = [1920,1080]
    cfg.task.net,cfg.task.attachment_profile = 'msd','D'
    with open_dict(cfg.task):
        cfg.task.observer,cfg.task.payload_scenarios = 'S4',read(args.output/'scenes.json')
        cfg.task.forest_preload = True
    cfg.task.env.max_episode_length = ticks
    app = init_simulation_app(cfg)
    online = Flight(args,cases,forests,refs=refs)
    try:
        fly(cfg,args.output,cases,refs,True,forests,args.video,online)
    finally:
        online.close()
        app.close()


if __name__=='__main__':
    main()
