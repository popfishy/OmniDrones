"""Run one synchronous batch of continuous pickup flights in Isaac Sim 4.1."""

import argparse
from datetime import datetime
from pathlib import Path
import json
import shutil
import traceback

import numpy as np
from omegaconf import open_dict
import torch

from omni_drones import init_simulation_app
from omni_drones.controllers.net_transport import TransportControl
from omni_drones.controllers.pickup import PickupObserver
from omni_drones.planning.net_dynamics import CORNERS, REST, equilibrium
from omni_drones.planning.net_attachment import PROFILES
from research.common.runtime import evaluation_config, save_csv, write
from .reference import DT, scenario, measurement, tables, empty_brake


@torch.no_grad()
def fly(cfg,args,cases,folder):
    from omni_drones.envs.transport.net_transport import NetTransport
    env = NetTransport(cfg)
    env.eval()
    env.contact_model = 'smooth'
    env.set_seed(args.base)
    tensor = env.start.new_tensor
    shape = equilibrium(REST[CORNERS],80.,connector=PROFILES['D'])
    heights = np.array([case['height'] for case in cases])
    starts = np.array([case['start'] for case in cases])
    env.start.copy_(tensor(starts))
    env.start[:,2] -= float(shape[:,2].mean())
    positions,rotations = env.node_template
    delta = tensor(shape-REST).expand(args.count,-1,-1).clone()
    along = (REST[:,0]+.625)/1.25
    across = (.625-REST[:,1])/1.25
    weights = np.stack([(1-along)*(1-across),along*(1-across),(1-along)*across,along*across])
    delta[:,:,2] += tensor(heights@weights)
    height_offset = tensor(heights)
    env.node_template = positions+delta,rotations
    env.reset_templates[0][0][:,:,2] += tensor(heights)
    env.hover_position[:,:,2] += tensor(heights)
    controller = TransportControl(env,'sharing',.65,1.)
    controller.allocator.limit_unload_rate = True
    observer = PickupObserver('S4',[case['id'] for case in cases],controller.flight,env.group,
                              env.max_episode_length,env.substeps,args.stress)
    observer.variant = args.variant
    observer.cruise = args.speed
    controller.observer = observer
    if args.video:
        env.sim.render()
    if args.stage=='check':
        env.reset()
        env.released.fill_(True)
        observer.age_ticks.fill_(3)
    state = env.reset()
    assert not (env.released.any() or observer.age_ticks.any() or env.fail.any() or env.normal_memory.any())
    initial = env.command_position.clone()
    print('RESET',env.net_center[0],initial[0],env.attachment_error.max(),env.virtual_error.max(),flush=True)
    targets = np.array([measurement(case,args.stress) for case in cases])
    if args.stage=='empty':
        targets[:,1] = 0.
    observer.target = tensor(targets)
    clock = np.arange(env.max_episode_length+1)*DT-3.
    packet,mid = tables(args,starts,targets,clock)
    turns = {}
    if args.route=='paper-circle':
        from .transfer import circle,connect,adapt,schedule
        route = circle()
        turns = connect(packet,args.speed,route,args.overlap)
        switch = schedule(args.speed,args.overlap)[0]
    command,path,forces,normals = map(tensor,packet)
    np.savez_compressed(folder/'plan.npz',reference=packet[1],command=packet[0],target=targets,mid=mid,**turns)
    camera = None
    if args.video:
        from research.transport.record import TransportCamera
        from .score import LiveScore
        scoring = LiveScore(args)
        camera = TransportCamera(env,args,folder,path[::8,0,0]+env.envs_positions[0])
    samples,history,estimates = [],[],[]
    previous = controller.corner_force.clone()
    unsafe = torch.zeros_like(env.released)
    for tick in range(1,env.max_episode_length+1):
        if tick==376:
            env.conditioning = False
        if tick==round((mid+3.86)/DT) and args.speed>=4.5:
            adjustment = tensor(empty_brake(clock-mid))
            command[tick:,:,:,:,0] += adjustment[tick:,None,:,None]*(observer.age_ticks==0)[None,:,None,None]
        if turns and tick==switch and args.variant>=4:
            adapt((command,path,forces,normals),observer,route,args.speed,args.overlap)
        env.command_position.copy_(initial+command[tick,:,0])
        env.command_position[:,:,2] -= height_offset*min(1.,tick/300.)
        env.command_velocity.copy_(command[tick,:,1])
        env.feedforward.copy_(command[tick,:,2])
        env.transport_reference.copy_(path[tick])
        env.reference = env.transport_reference[:,0]
        env.planned_force = forces[tick]
        env.planned_normal = normals[tick]
        try:
            state = env._step(state)
        except BaseException:
            if camera:
                camera.writer.close()
            raise
        slew = (controller.corner_force-previous).abs().amax(1)/DT
        previous.copy_(controller.corner_force)
        unsafe |= slew>18.001
        failures = torch.cat((env.fail,controller.unsafe_attitude[:,None],unsafe[:,None]),1)
        samples.extend(env.contact_samples)
        estimates.append(observer.metrics.clone())
        history.append(torch.cat((env.net_center,env.net_velocity,env.payload,env.velocity,env.normal,
            env.peaks[:,:9],env.spacing[:,None],slew[:,None],failures,controller.corner_force,
            env.drone.pos[:,:,2],env.corners[:,:,2],controller.residual[:,None],controller.rank[:,None]),1))
        if camera:
            lost = camera.score is None and scoring.lost(torch.stack(env.contact_samples)[:,0].cpu().numpy())
            camera.frame(tick,lost or bool(failures[0].any()))
        if tick%125==0 or tick==env.max_episode_length:
            print('FLIGHT',tick,history[-1][0,:12].cpu().numpy().round(3),'released',int(env.released.sum()),
                  'failed',int(failures.any(1).sum()),'tip',round(float(env.peaks[:,:4].max()),4),flush=True)
        if env.hard_stop.all():
            break
    np.savez_compressed(folder/'trace.npz',data=torch.stack(history).cpu().numpy(),
                        samples=torch.stack(samples).cpu().numpy(),observer=torch.stack(estimates).cpu().numpy())
    from .score import evaluate
    rows = evaluate(folder)
    save_csv(folder/'episodes.csv',rows)
    if camera:
        camera.finish(rows[0])
    print('COMPLETE',folder,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['check','empty','nominal','generalization','mission'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--base',type=int,default=8100000)
    parser.add_argument('--count',type=int,default=1)
    parser.add_argument('--ms',type=int,choices=(1,2),default=2)
    parser.add_argument('--variant',type=int,choices=range(5),default=4)
    parser.add_argument('--speed',type=float,default=2.)
    parser.add_argument('--height',type=float,default=-.59)
    parser.add_argument('--pitch',type=float,default=.075)
    parser.add_argument('--rise',type=float,default=.32)
    parser.add_argument('--spread',type=float,default=0.)
    parser.add_argument('--cushion',type=float,default=0.)
    parser.add_argument('--stress',choices=['none','bias','occlusion'],default='none')
    parser.add_argument('--sweep',type=json.loads)
    parser.add_argument('--intercept',type=float,nargs=6)
    parser.add_argument('--overlap',type=float,default=2.3)
    parser.add_argument('--brake-filter',type=float,default=0.)
    parser.add_argument('--video',action='store_true')
    args = parser.parse_args()
    if args.count<1 or (args.video and args.count!=1) or (args.sweep and len(args.sweep)!=args.count):
        parser.error('Use one slot per video and one sweep point per environment')
    if shutil.disk_usage('.').free<30*1024**3:
        parser.error('Less than 30 GB free')
    args.mode,args.net,args.attachment_profile,args.preload = 'loaded','msd','D',False
    args.contact_model,args.method,args.shared_nodes = 'smooth','A'+str(args.variant),False
    args.route,args.level,args.planner = 'paper-circle' if args.stage=='mission' else 'line',2,'pickup-minco'
    cases = [scenario(args.base+slot,args.stage) for slot in range(args.count)]
    folder = args.output/('video' if args.video else 'episodes')/(args.stage+datetime.now().strftime('-%H%M%S-%f'))
    folder.mkdir(parents=True)
    write(folder/'config.json',dict(vars(args),output=str(folder)))
    write(folder/'scenes.json',cases)
    cfg = evaluation_config(args.count,args.video,'NetTransport',['task.mode=loaded',f'task.sim.dt={args.ms/1000}'])
    cfg.task.net = 'msd'
    cfg.task.attachment_profile = 'D'
    with open_dict(cfg.task):
        cfg.task.pickup = True
        cfg.task.observer = 'S4'
        cfg.task.payload_scenarios = cases
        cfg.task.sensor_stress = args.stress
    cfg.task.env.max_episode_length = int(np.ceil((5.+43.2/args.speed)/DT))
    if args.route=='paper-circle':
        from .transfer import JOIN,schedule
        cfg.task.env.max_episode_length = schedule(args.speed,args.overlap)[1]-JOIN+int(np.ceil(17.376/DT))+250
    if args.video:
        cfg.viewer.resolution = [1920,1080]
        cfg.task.sim.enable_scene_query_support = False
        cfg.task.origin = cases[0]['start']
    app = init_simulation_app(cfg)
    try:
        fly(cfg,args,cases,folder)
    except BaseException as error:
        traceback.print_exc()
        write(folder/'abort.json',dict(reason=str(error),allocated=args.count,video_incomplete=args.video))
        raise
    finally:
        app.close()


if __name__=='__main__':
    main()
