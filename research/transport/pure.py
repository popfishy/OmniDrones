"""Transport-only Isaac runs; the route clock never depends on capture events."""

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import traceback

import numpy as np
import torch

from omni_drones import init_simulation_app
from omni_drones.controllers.net_transport import TransportControl
from omni_drones.planning.net_attachment import PROFILES
from research.common.runtime import evaluation_config, save_csv, write
from research.transport.mission import prepare, rotation, tables, score


def record_abort(folder,args,reason):
    if not (folder/'episodes.csv').exists():
        save_csv(folder/'episodes.csv',[dict(slot=slot,scene=args.base+slot,mode=args.mode,passed=0,failures=reason)
                                        for slot in range(args.count)])
    write(folder/'abort.json',dict(reason=reason,allocated=args.count,video_incomplete=args.video))


@torch.no_grad()
def fly(cfg, args, folder, plan, setup=None):
    from omni_drones.envs.transport.net_transport import NetTransport
    if setup is None:
        env = NetTransport(cfg)
        env.shared_nodes = args.shared_nodes and args.contact_model != 'smooth'
        env.contact_model = args.contact_model
        if args.video:
            clock = env.sim.current_time
            env.sim.render()
            assert abs(env.sim.current_time-clock)<1e-7
            print('VIEWPORT_READY',flush=True)
        shape = None
        if args.preload:
            from omni_drones.planning.net_dynamics import CORNERS, REST, equilibrium
            shape = equilibrium(REST[CORNERS], args.stiffness,connector=PROFILES[args.attachment_profile])
            positions, rotations = env.node_template
            env.node_template = positions + positions.new_tensor(shape - REST), rotations
        env.eval()
        controller = TransportControl(env, args.method, .65, 1.)
        if args.rate_limited:
            controller.allocator.limit_unload_rate = True
        actual = (env.group.attachment_stiffness,env.group.attachment_damping,env.group.attachment_max_force,controller.allocator.limit)
        if actual!=PROFILES[args.attachment_profile]:
            raise ValueError('Simulation and planning connector settings differ')
        print('CONNECTOR',args.attachment_profile,actual,'payload kg',args.payload_mass,flush=True)
    else:
        env, controller, shape = setup
    env.set_seed(args.base)
    env.ready_tick = 500
    env.group.collect_coupling_load = True
    random = np.random.default_rng(args.base)
    env.start[:, :2] = env.start.new_tensor(random.uniform(-.03, .03, (args.count, 2)))
    env.start[:, 2] = 3.64 if env.loaded else 3.2
    if plan is not None:
        env.start += env.start.new_tensor(plan['knots'][0,0,:3]-[0.,0.,3.2])
    if env.loaded and not args.payload_scenarios:
        env.payload_offset[:, :2] = env.start.new_tensor(random.uniform(-.003, .003, (args.count, 2)))
        env.payload_offset[:, 0] += args.offset
    if args.design == 'symmetry':
        env.start[:,:2] = env.start.new_tensor(np.random.default_rng(args.base).uniform(-.03,.03,2))
        if env.loaded:
            env.payload_offset[:, :2] = 0.
            env.payload_offset[4:8,0] = env.start.new_tensor([-.003,.003,-.003,.003])
    if args.design in ('transport','maneuver'):
        for slot in range(args.count):
            identifier = args.base + slot
            scene = np.random.default_rng(identifier - identifier % 2)
            env.start[slot,:2] = env.start.new_tensor(scene.uniform(-.03, .03, 2))
            if env.loaded and not args.payload_scenarios:
                env.payload_offset[slot,:2] = env.start.new_tensor([args.offset, 0.])
    if args.planner=='dynamic-minco' or (args.net=='msd' and plan is not None):
        for slot in range(args.count):
            scene = np.random.default_rng(args.base+slot)
            env.start[slot,:2] = env.start.new_tensor(plan['knots'][0,0,:2]+scene.uniform(-.03,.03,2))
            if env.loaded and not args.payload_scenarios:
                env.payload_offset[slot,:2] = env.start.new_tensor(scene.uniform(-.003,.003,2))
    if args.review and args.planner=='dynamic-minco':
        from omni_drones.utils.torch import quat_mul
        transform = env.start.new_tensor(np.stack([rotation(args,slot) for slot in range(args.count)]))
        angle = torch.atan2(transform[:,0,1],transform[:,0,0])
        env.yaw[:] = angle[:,None,None]
        quaternion = env.start.new_zeros((args.count,1,4))
        quaternion[:,0,0] = torch.cos(angle/2)
        quaternion[:,0,3] = torch.sin(angle/2)
        if args.rotate_payload:
            env.rotation = quat_mul(quaternion[:,0],env.rotation)
        center = env.envs_positions[:,None]+env.start.new_tensor(cfg.task.origin)
        for positions,rotations,*_ in [env.node_template,*env.reset_templates]:
            positions.copy_(center+(positions-center)@transform)
            rotations.copy_(quat_mul(quaternion.expand_as(rotations),rotations))
        env.formation.copy_(env.formation@transform)
        env.hover_position.copy_(env.hover_position.mean(1,keepdim=True)+env.formation)
        shape = shape@transform.cpu().numpy()
    if args.review:
        from research.transport.flight import review_start
        for slot in range(args.count):
            start,offset = review_start(args,slot,plan['knots'][0,0,:3])
            env.start[slot,:2] = env.start.new_tensor(start[:2])
            if env.loaded and not args.payload_scenarios:
                env.payload_offset[slot,:2] = env.start.new_tensor(offset)
    if args.screen:
        env.payload_offset[:, 0] = env.start.new_tensor([-.08*(slot//5) for slot in range(args.count)])
    if args.reset_check:
        state = env.reset()
        for _ in range(12):
            state = env._step(state)
        if not env.loaded and args.count>1:
            before = env.group.net_nodes_view.get_world_poses(clone=True)[0][1:]
            env._reset_idx(torch.tensor([0],device=env.device))
            torch.testing.assert_close(env.group.net_nodes_view.get_world_poses()[0][1:],before,rtol=0.,atol=.0002)
        if env.loaded:
            env.normal_memory[0].fill_(1.)
    state = env.reset()
    initial = env.command_position.clone()
    seconds = np.arange(env.max_episode_length + 3) * .008
    ramp = np.clip(seconds / 3.2, 0., 1.)
    rise = ramp**3 * (10 - 15*ramp + 6*ramp**2)
    drop = (1-np.exp(-4*seconds)*(1+4*seconds))*(1-rise)
    cushion = np.clip((seconds-.16)/.85,0.,1.)
    altitude = (.09 if env.loaded else .44)*rise - args.drop*drop
    if env.loaded:
        altitude -= .016*np.sin(np.pi*cushion)**4
    if args.soft_seat:
        from research.transport.seating import cushion_height
        altitude += cushion_height(seconds)
    rate = np.gradient(altitude, .008)
    table = initial.new_tensor(np.stack((altitude, rate, np.gradient(rate, .008)), -1))
    width = initial.new_tensor([(.24 - .12*(slot%5)) if args.screen else args.spread for slot in range(args.count)])
    phase = np.clip(seconds/.75, 0., 1.)
    sweep = phase**3*(10-15*phase+6*phase**2)
    change = initial.new_tensor(np.stack([sweep, np.gradient(sweep,.008), np.gradient(np.gradient(sweep,.008),.008)],-1))
    spread = width[:,None,None]*env.formation[..., :2]/.625
    if args.review:
        from research.transport.flight import formation_noise
        spread += initial.new_tensor(np.stack([formation_noise(args,slot) for slot in range(args.count)]))
    motion = np.zeros((len(seconds), args.count, 4, 3))
    if args.route == 'probe':
        for slot in range(args.count):
            if args.design == 'symmetry':
                phase = np.clip((seconds-4.5)/2.5,0.,1.)
                pulse = .12*np.sin(np.pi*phase)**4
                axis = 1 if slot in (2,3) else 0
                motion[:,slot,:,axis] = pulse[:,None]*(-1 if slot in (1,3,6,7) else 1)
                continue
            if args.design in ('transport','maneuver'):
                identifier = args.base + slot
                scene = np.random.default_rng(identifier - identifier % 2 + 1000000)
                phase = np.clip((seconds - 4.5) / scene.uniform(2.2, 2.8), 0., 1.)
                pulse = np.sin(np.pi * phase)**4 * scene.uniform(.09, .16)
                if args.design=='maneuver':
                    pulse *= 1.85
                axis = identifier % 100000 // 2 % 6
                sign = 1. if identifier % 2 == 0 else -1.
                if axis < 3:
                    motion[:, slot, :, axis] = sign * pulse[:, None] * (.5 if axis == 2 else 1.)
                elif axis == 3:
                    motion[:, slot, :, 0] = pulse[:, None]
                    motion[:, slot, :, 1] = (sign * pulse * np.cos(np.pi * phase))[:, None]
                elif axis == 4:
                    motion[:, slot, :, 2] = sign * .18 * pulse[:, None] * np.array([1., 0., 0., -1.])
                else:
                    motion[:, slot, :, 0] = sign * (phase**3 * (10 - 15*phase + 6*phase**2) * .32)[:, None]
                continue
            phase = np.clip((seconds-4.5)/random.uniform(2.2, 2.8), 0., 1.)
            pulse = np.sin(np.pi*phase)**4
            amplitude = random.uniform(.09,.16) * (-1 if slot%2 else 1)
            axis = slot//2%5
            if axis < 3:
                motion[:,slot,:,axis] = pulse[:,None]*amplitude*(.5 if axis==2 else 1.)
            elif axis == 3:
                motion[:,slot,:,0] = pulse[:,None]*.12
                motion[:,slot,:,1] = (pulse*np.cos(np.pi*phase))[:,None]*amplitude
            else:
                motion[:,slot,:,2] = pulse[:,None]*amplitude*.18*np.array([1.,0.,0.,-1.])
    speed_table = np.gradient(motion,.008,axis=0)
    commands = initial.new_tensor(np.stack((motion,speed_table,np.gradient(speed_table,.008,axis=0)),axis=2))
    if plan is not None:
        from research.transport.flight import flight_tables,normal_table
        generate = flight_tables if args.planner=='dynamic-minco' else tables
        commands, path, forces = map(initial.new_tensor,generate(plan,args,seconds))
        if controller.predictive:
            normals = initial.new_tensor(normal_table(plan,args,seconds))
    print('RESET', env.net_center[0], env.hover_position[0], env.attachment_error.max(), env.virtual_error.max(),
          env.controller.mass, controller.maximum, controller.span, controller.net_mass, controller.rope_mass, flush=True)
    if args.preload:
        expected = env.start[:, None] + env.start.new_tensor(shape)
        torch.testing.assert_close(env._link_poses()[0], expected, atol=.0003, rtol=0.)
        assert env.attachment_error.max() < .12 and env.virtual_error.max() < .40
    else:
        assert env.attachment_error.max() < .001 and env.virtual_error.max() < .005
        torch.testing.assert_close(env.net_center,env.start,atol=.0003,rtol=0.)
    torch.testing.assert_close(env.drone.pos,initial,atol=.0003,rtol=0.)
    if args.reset_check:
        assert not bool(env.fail.any()|env.depth.any()|controller.allocator.previous.any()|controller.flight.count.any())
        assert not bool(env.normal_memory.any()|env.payload_escape.any()|env.payload_clearance.any())
        print('RESET_CHECK_OK',flush=True)
    if args.design in ('transport','symmetry','maneuver'):
        np.savez_compressed(folder / 'inputs.npz', scene=np.arange(args.base, args.base+args.count),
                            start=env.start.cpu().numpy(), offset=env.payload_offset.cpu().numpy(), motion=motion)
    camera = None
    if args.video:
        from research.transport.record import TransportCamera
        origin = env.start[0]+env.envs_positions[0]
        if env.loaded:
            origin = origin - origin.new_tensor([0.,0.,.44])
        route = None if plan is None else path[::8,0,0]+origin
        camera = TransportCamera(env,args,folder,route)
    def advance(state):
        try:
            return env._step(state)
        except BaseException:
            if camera:
                camera.writer.close()
            raise

    prep = []
    if env.loaded:
        if args.preopen:
            opening = .22*env.formation[...,:2]/.625
            phase = np.clip((seconds-.25)/1.8,0.,1.)
            sweep = phase**3*(10-15*phase+6*phase**2)
            rate = np.gradient(sweep,.008)
            opening_table = initial.new_tensor(np.stack((sweep,rate,np.gradient(rate,.008)),axis=1))
        for tick in range(1,376):
            if args.preopen:
                env.command_position[...,:2] = initial[...,:2]+opening*opening_table[tick,0]
                env.command_velocity[...,:2] = opening*opening_table[tick,1]
                env.feedforward[...,:2] = opening*opening_table[tick,2]
            state = advance(state)
            prep.append(torch.cat((env.fail, controller.unsafe_attitude[:,None], env.peaks), -1))
            if camera and tick<375:
                camera.frame(tick-375,bool(env.fail[0].any()|controller.unsafe_attitude[0]))
        np.savez_compressed(folder / 'conditioning.npz', data=torch.stack(prep).cpu().numpy())
        print('PREP', env.fail.any(0), env.net_center[0], flush=True)
        state = env.seat_payload()
        if camera:
            camera.frame(0,bool(env.fail[0].any()|controller.unsafe_attitude[0]))
        env.start[:, 2] -= .44
        env.transport_reference[:, 0] = env.start
        print('SEATED', env.payload[0], flush=True)
    history = []
    contact = []
    substeps = []
    allocation = []
    estimates = []
    controller.profile = controller.predictive or (args.planner=='dynamic-minco' and 7400000<=args.base<7500000)
    for tick in range(1, env.max_episode_length + 1):
        if tick==626 and args.load_trim!='none':
            from research.transport.load_response import adapt_carriers
            adaptation = adapt_carriers(args.output.parent/'planner/load-response',args,plan,controller.observer,
                                        commands,forces,normals,path)
            write(folder/'adaptation.json',adaptation)
        env.command_position[..., :2] = initial[..., :2] + spread*change[tick, 0]
        env.command_velocity[..., :2] = spread*change[tick, 1]
        env.feedforward[..., :2] = spread*change[tick, 2]
        if args.preopen:
            env.command_position[...,:2] += opening*(1.-opening_table[tick,0])
            env.command_velocity[...,:2] -= opening*opening_table[tick,1]
            env.feedforward[...,:2] -= opening*opening_table[tick,2]
        env.command_position[..., 2] = initial[..., 2] + table[tick, 0]
        env.command_velocity[..., 2] = table[tick, 1]
        env.feedforward[..., 2] = table[tick, 2]
        env.command_position += commands[tick,:,0]
        env.command_velocity += commands[tick,:,1]
        env.feedforward += commands[tick,:,2]
        env.transport_reference.copy_(commands[tick].mean(2) if plan is None else path[tick])
        if plan is not None and tick>=625 and args.planner in ('joint-minco','dynamic-minco'):
            env.planned_force = forces[tick]
            if controller.predictive:
                env.planned_normal = normals[tick]
        env.transport_reference[:,0] += env.start
        env.reference = env.transport_reference[:,0]
        state = advance(state)
        if args.observer!='none':
            estimates.append(controller.observer.metrics.clone())
        if plan is not None and tick>=625 and controller.predictive:
            allocation.append(torch.cat((controller.prediction,controller.moment_error),-1))
        if env.loaded:
            substeps.extend(env.contact_samples)
            contact.append(torch.cat((env.cube.get_world_poses(clone=False)[1],
                                      env.cube.get_velocities(clone=False)[:, 3:], env.normal_memory.flatten(1)), -1))
        if camera:
            slew = args.rate_limited and tick>1 and (controller.corner_force[0]-history[-1][0,216:220]).abs().max()>.008*18.001
            camera.frame(tick,bool(env.fail[0].any()|controller.unsafe_attitude[0]) or bool(slew))
        history.append(torch.cat((env.net_center, env.net_velocity, env.payload, env.velocity, env.normal,
            env.force, env.corners[..., 2], -env.group.coupling_force[..., 2], env.attachment_error[:, None],
            env.virtual_error[:, None], env.depth[:, None], env.spacing[:, None], env.fail, controller.unsafe_attitude[:, None],
            env.transport_reference.flatten(1), -env.group.coupling_force.flatten(1), env.corners.flatten(1),
            env.drone.pos.flatten(1), env.command_position.flatten(1),
            (env.group.net_nodes_view.get_world_poses(clone=False)[0]-env.envs_positions[:,None]).flatten(1),
            env.group.relative_tip.flatten(1), controller.corner_force, controller.residual[:,None], controller.fallback[:,None],
            controller.rank[:,None],controller.condition[:,None],controller.flight.saturated, env.peaks,
            env.group.tip_state.flatten(1), env.group.net_nodes_view.get_velocities(clone=False)[..., :3].flatten(1)), -1))
        if tick % 125 == 0 or tick == 1:
            print(tick, history[-1][0,:18].cpu().numpy().round(3), flush=True)
    data = torch.stack(history).cpu().numpy()
    if estimates:
        estimates = torch.stack(estimates).cpu().numpy()
        np.savez_compressed(folder/'observer.npz',data=estimates,columns=controller.observer.columns)
    if allocation:
        np.savez_compressed(folder/'prediction-control.npz',from_tick=625,values=torch.stack(allocation).cpu().numpy(),
                            allocation_ms=controller.latency)
    elif controller.profile:
        np.savez_compressed(folder/'allocation.npz',allocation_ms=controller.latency)
    if contact:
        substeps = torch.stack(substeps).cpu().numpy()
        np.savez_compressed(folder / 'support.npz', samples=substeps,
                            columns=['vertical_N','upward','spacing_m','depth_m'],ms=args.ms)
        np.savez_compressed(folder / 'contact.npz', state=torch.stack(contact).cpu().numpy(), edges=env.net_edges.cpu().numpy())
    np.savez_compressed(folder / 'trace.npz', data=data, start=env.start.cpu().numpy(), origins=env.envs_positions.cpu().numpy())
    records = []
    for slot in range(args.count):
        trace = data[:, slot]
        tail = trace[min(env.ready_tick,len(trace)-1):]
        bad = trace[:, 30:39].any(1)
        error = float(np.sqrt(((tail[:, :3] - tail[:,39:42])**2).sum(1).mean()))
        speed = float(np.sqrt((tail[:, 3:6]**2).sum(1).mean()))
        offset = float(np.linalg.norm(tail[:, 6:8] - tail[:, :2], axis=1).max())
        force = float(tail[:, 17].mean())
        case = args.payload_scenarios[slot] if args.payload_scenarios else None
        mass = case['mass_kg'] if case else args.payload_mass
        passed = not bad.any() and error <= .1 and speed <= .15 and offset <= .10 and (not env.loaded or abs(force/(9.81*mass)-1) <= .05)
        records.append(dict(slot=slot, mode=args.mode, passed=int(passed), rms=error, speed=speed, offset=offset,
            force=force, depth=float(trace[:, 28].max()), tip=float(max(trace[:, 26].max(),trace[:,228:232].max())),
            mesh=float(max(trace[:, 27].max(),trace[:,236].max())), scene=args.base+slot,
            first_failure=int(bad.argmax()+1) if bad.any() else 0,
            failures='|'.join(np.array((*env.failure_names,'attitude'))[trace[:, 30:39].any(0)])))
        if case:
            records[-1].update(shape=case['shape'],group=case['group'],mass_kg=mass,observer=args.observer,
                               clearance_m=float(env.payload_clearance[slot]),under=int(env.payload_escape[slot,0]),
                               side=int(env.payload_escape[slot,1]))
            if args.observer!='none':
                estimate = float(estimates[624,slot,controller.observer.columns.index('mass_kg')])
                records[-1].update(estimate_kg=estimate,mass_error_g=abs(mass-estimate)*1000.)
        if plan is not None:
            records[-1].update(score(trace,plan,args,slot,substeps[:,slot] if env.loaded else None))
            row = records[-1]
            if row.get('first_slew'):
                row['first_failure'] = min(row['first_failure'] or row['first_slew'],row['first_slew'])
                row['failures'] = (row['failures']+'|slew').lstrip('|')
    save_csv(folder / 'episodes.csv', records)
    if camera:
        camera.finish(records[0])
    print('COMPLETE', sum(row['passed'] for row in records), records[0], flush=True)
    return env, controller, shape


def main():
    from research.transport.flight import TURN_SHIFTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('route', choices=['hover','probe','paper-circle','spatial','figure-eight','brake-line'])
    parser.add_argument('--mode', choices=['empty', 'loaded'], required=True)
    parser.add_argument('--net', choices=['hybrid', 'msd'], default='hybrid')
    parser.add_argument('--attachment-profile',choices=tuple(PROFILES),default='A')
    parser.add_argument('--payload-mass',type=float,choices=(.1,.2,.3),default=.2)
    parser.add_argument('--stiffness', type=float, default=80.)
    parser.add_argument('--preload', action='store_true')
    parser.add_argument('--design', choices=['legacy','transport','symmetry','maneuver'], default='legacy')
    parser.add_argument('--batches', type=int, default=1)
    parser.add_argument('--validation-base', type=int)
    parser.add_argument('--decay', action='store_true')
    parser.add_argument('--damping', type=float, default=.2)
    parser.add_argument('--planner', choices=['hold','smooth','center-minco','joint-minco','dynamic-minco'], default='hold')
    parser.add_argument('--calibration')
    parser.add_argument('--lead',type=float,default=.19)
    parser.add_argument('--preview',type=int,choices=range(5),default=0)
    parser.add_argument('--rotate-payload',action='store_true')
    parser.add_argument('--shared-nodes',action='store_true')
    parser.add_argument('--contact-model',choices=['legacy','smooth'],default='legacy')
    parser.add_argument('--payload-split',choices=['check','develop','test','retest'])
    parser.add_argument('--diagnostic-level',type=int,choices=[0,1])
    parser.add_argument('--soft-seat',action='store_true')
    parser.add_argument('--load-trim',choices=['none','preview','curvature','response','blend','relief','dual','span','bank','lift','liftblend','tangent','gentle'],default='none')
    parser.add_argument('--observer',choices=['none','S0','S1','S2','S3','S4'],default='none')
    parser.add_argument('--sensor-stress',choices=['none','occlusion','bias'],default='none')
    parser.add_argument('--spot-check',action='store_true',help='Skip full-series promotion/review gates for small random spot checks')
    parser.add_argument('--empty-evidence')
    parser.add_argument('--center-route',action='store_true')
    parser.add_argument('--indi-response',action='store_true')
    parser.add_argument('--preopen',action='store_true')
    parser.add_argument('--variant',choices=['shaped','sustained','balanced','turns','guided','tight','prebank',
                                            'arcbase','hcircle','hspatial','height','height2','height3','height4','height5',*TURN_SHIFTS,
                                            'tilted','bankblend','verticaltrim','softtrim','spreadtrim','tensionarc','openarc','liftarc',
                                            'spreadarc','earlyspread','fullspread','widespread','holdspan',
                                            'wide','lemniscate','relief','redistributed','rounded','direct','swift','reversal','reversalguard',
                                            'trimmed','regulated','stablebankref','swept','wider','lowerloop','steadyloop','tensioned',
                                            'continuityref','iterloop','compensated','untrimmed','dilated','bothref',
                                            'retimed','softbank','lagref','windowarc','smootharc','payloadtrim','nettrim','turnbrake','coast','guarded','alongtrack','tangentbrake',
                                            'reservearc','marginarc','entryarc','room3ref','bridge3ref','corridor','loadlead','looptrim','bankfilter','braketrim','halftrim'],default='shaped')
    parser.add_argument('--method', choices=['lee','indi','allocated','coordinated','inverse','balanced','predictive','separated','damped','sharing','wrench'], default='allocated')
    parser.add_argument('--level',type=int,choices=range(5),default=3)
    parser.add_argument('--lean',type=float,default=.35)
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--video',action='store_true')
    parser.add_argument('--reset-check',action='store_true')
    parser.add_argument('--sustained',action='store_true')
    parser.add_argument('--review',action='store_true')
    parser.add_argument('--pace',type=float,default=1.)
    parser.add_argument('--ms', type=int, choices=[1, 2], default=2)
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--drop', type=float, default=0.)
    parser.add_argument('--spread', type=float, default=0.)
    parser.add_argument('--offset', type=float, default=0.)
    parser.add_argument('--screen', action='store_true')
    parser.add_argument('--base', type=int, default=6100000)
    parser.add_argument('--output', type=Path, default=Path('quality_reports') / datetime.now().strftime('%y-%m-%d-net_minco_transport'))
    args = parser.parse_args()
    args.rate_limited = (args.planner=='dynamic-minco' and args.contact_model=='smooth'
                         and args.attachment_profile=='D' and args.method in ('sharing','wrench'))
    args.payload_scenarios = None
    if args.diagnostic_level is not None and (args.payload_split!='develop' or args.observer!='S4'
            or args.output.name!='low-speed' or args.load_trim!='preview' or not args.soft_seat):
        parser.error('Reduced-speed diagnostics require separate S4 development preview flights')
    if args.load_trim!='none' and (args.observer!='S4' or args.payload_split not in ('develop','test','retest')
                                   or args.method not in ('sharing','wrench')):
        parser.error('Adaptive preview requires a reviewed S4 flight')
    if args.payload_split:
        from research.transport.payload_cases import payload_batch
        if (args.net!='msd' or args.mode!='loaded' or args.contact_model!='smooth' or not args.preload
                or args.attachment_profile!='D' or args.payload_mass!=.2 or args.batches!=1 or args.spot_check
                or args.offset or args.screen or args.rotate_payload or args.design=='symmetry'):
            parser.error('Payload cases require one 200 g prior, D-profile smooth loaded MSD batch')
        if args.payload_split=='check':
            if args.route not in ('hover','probe','brake-line'):
                parser.error('Use check cases only for physics validation')
        elif (args.observer=='none' or args.level!=2 or args.route not in ('paper-circle','spatial','figure-eight')
              or not args.review or args.planner!='dynamic-minco' or args.center_route!=(args.route=='spatial')):
            parser.error('Payload transport requires a reviewed L2 route and an observer')
        args.payload_scenarios = payload_batch(args.payload_split,args.base,args.count)
    elif args.observer!='none' or args.sensor_stress!='none' or args.soft_seat:
        parser.error('Observer requires a payload split')
    if args.mode=='empty':
        args.payload_mass = 0.
    if (args.attachment_profile!='A' or args.payload_mass not in (0.,.2)) and (args.net!='msd' or not args.preload):
        parser.error('New connector and payload experiments require preloaded MSD')
    if args.contact_model == 'smooth':
        args.shared_nodes = False
    if args.shared_nodes and not (args.mode=='loaded' and args.net=='msd' and args.preload):
        parser.error('Shared endpoint contacts require a preloaded loaded MSD net')
    if args.empty_evidence and not (args.mode=='loaded' and args.planner=='dynamic-minco'
                                    and (args.shared_nodes or args.contact_model=='smooth')):
        parser.error('External empty flights require loaded dynamic transport')
    if args.spot_check and (args.review or args.count > 5):
        parser.error('Spot checks are limited to five diagnostic scenes')
    if args.design=='symmetry' and (args.route!='probe' or args.count!=10 or args.offset or args.screen):
        parser.error('Symmetry probes require ten matched slots without other perturbations')
    if args.batches < 1 or (args.batches > 1 and (args.route!='probe' or args.design not in ('transport','maneuver') or args.video)):
        parser.error('Multiple batches require non-video transport probes')
    if args.validation_base is not None and (args.batches % 2 or args.validation_base < args.base + args.batches//2 * args.count):
        parser.error('Validation requires disjoint, equal-sized probe groups')
    if args.decay and args.route!='probe':
        parser.error('Extended decay measurement requires probe')
    if args.preload and args.net != 'msd':
        parser.error('Static node initialization requires the independent MSD net')
    if args.design in ('transport','maneuver') and args.route not in ('hover','probe'):
        parser.error('Transport design is for hover and probe only')
    if args.net == 'msd' and (not np.isfinite([args.stiffness,args.damping]).all() or args.stiffness <= 0 or args.damping < 0 or args.count > 10):
        parser.error('MSD requires positive stiffness, nonnegative damping and batches of at most ten')
    if args.method in ('predictive','separated','damped','sharing','wrench') and args.planner!='dynamic-minco':
        parser.error('Predictive allocation requires dynamic MINCO references')
    if args.preview and args.planner!='dynamic-minco':
        parser.error('Command preview requires dynamic MINCO references')
    if args.variant in ('room3ref','bridge3ref') and (args.planner,args.route,args.mode,args.level)!=('dynamic-minco','paper-circle','loaded',3):
        parser.error('Per-corner headroom requires the loaded L3 dynamic circle')
    if args.variant in ('alongtrack','tangentbrake') and ((args.planner,args.route,args.mode)!=('dynamic-minco','paper-circle','empty') or args.level<3):
        parser.error('Along-track correction requires empty L3 or L4 circles')
    if args.variant=='loadlead' and (args.planner,args.route,args.mode,args.level)!=('dynamic-minco','paper-circle','loaded',4):
        parser.error('Loaded tangent lead requires a loaded L4 circle')
    if args.variant=='looptrim' and (args.planner,args.route,args.mode,args.level)!=('dynamic-minco','figure-eight','empty',2):
        parser.error('Loop trim requires an empty L2 figure-eight')
    if args.variant in ('braketrim','halftrim') and (args.planner,args.route,args.mode,args.level,args.attachment_profile)!=('dynamic-minco','figure-eight','empty',2,'D'):
        parser.error('Braking correction requires an empty D-profile L2 figure-eight')
    if args.variant in ('bankblend','liftarc','spreadarc','earlyspread','fullspread','widespread',*TURN_SHIFTS) and (args.planner,args.route,args.mode,args.level,args.attachment_profile,args.payload_mass)!=('dynamic-minco','figure-eight','loaded',2,'D',.2):
        parser.error('Bank blending requires a 200 g D-profile L2 figure-eight')
    if args.variant in ('verticaltrim','softtrim','spreadtrim','reversal','reversalguard') and (args.planner,args.route,args.mode,args.level,args.attachment_profile,args.payload_mass)!=('dynamic-minco','spatial','loaded',2,'D',.2):
        parser.error('Vertical trim requires a 200 g D-profile L2 spatial flight')
    if args.variant=='payloadtrim' and (args.planner,args.route,args.mode,args.level,args.attachment_profile,args.payload_mass)!=(
            'dynamic-minco','figure-eight','loaded',2,'D',.2):
        parser.error('Payload trim requires a 200 g D-profile L2 figure-eight')
    if args.variant in ('nettrim','turnbrake','coast') and ((args.planner,args.route,args.level,args.attachment_profile)!=('dynamic-minco','figure-eight',2,'D')
                                    or args.payload_mass not in (0.,.2)):
        parser.error('Net trim requires a nominal D-profile L2 figure-eight')
    if args.variant in ('guarded','bankfilter','holdspan') and (args.route not in ('spatial','figure-eight') or
            (args.planner,args.mode,args.level,args.attachment_profile,args.payload_mass)!=('dynamic-minco','loaded',2,'D',.2)):
        parser.error('Earlier force warning requires 200 g D-profile spatial or figure-eight L2')
    if args.variant in ('compensated','windowarc','smootharc') and not (args.planner=='dynamic-minco' and args.mode=='loaded'
                                           and args.route in ('figure-eight','spatial')):
        parser.error('Use carrier correction for loaded spatial or figure-eight references')
    if args.indi_response and not (args.planner=='dynamic-minco' and args.route=='figure-eight' and args.mode=='empty'):
        parser.error('Second-order response audit is scoped to the empty dynamic figure-eight')
    if args.center_route and not (args.review and args.route=='spatial' and args.planner=='dynamic-minco'):
        parser.error('Centered rotation requires a spatial dynamic review')
    if args.rotate_payload and not (args.review and args.mode=='loaded' and args.planner=='dynamic-minco'):
        parser.error('Payload rotation requires a rotated loaded dynamic flight')
    if args.preopen and not (args.mode=='loaded' and args.planner=='dynamic-minco'):
        parser.error('Pre-opening requires a loaded dynamic flight')
    if args.planner=='dynamic-minco':
        if (args.net!='msd' or not args.preload or not args.calibration or args.method not in ('allocated','predictive','separated','damped','sharing','wrench')
                or (args.level>=3 and args.route!='paper-circle')
                or args.drop or args.spread or args.offset or args.screen or args.decay or args.sustained
                or not 0.<=args.lead<=.2 or args.stiffness!=80. or args.damping!=.2):
            parser.error('Require calibrated preloaded MSD, allocated controller and screened development inputs')
    elif args.net == 'msd' and args.planner != 'hold':
        if not (args.attachment_profile=='D' and args.preload and args.level<=2 and args.ms==2
                and args.shared_nodes==(args.mode=='loaded') and args.payload_mass in (0.,.2)
                and args.stiffness==80. and args.damping==.2 and 7400000<=args.base<7500000
                and args.base%2==0 and args.count==5 and not args.review and not args.video
                and not (args.drop or args.spread or args.offset or args.screen or args.decay)
                and (args.planner,args.method) in {('smooth','lee'),('smooth','allocated'),
                    ('center-minco','allocated'),('joint-minco','allocated'),('joint-minco','balanced')}):
            parser.error('Legacy MSD planners are restricted to five matched 3 N ablation scenes')
    if args.review and args.planner!='dynamic-minco' and (args.planner=='hold' or args.video or args.route!='paper-circle'):
        parser.error('Rotated review is implemented for non-video paper-circle trials only')
    if not np.isfinite(args.pace) or args.pace<=0 or (args.pace!=1 and not args.sustained):
        parser.error('Positive pace weight requires --sustained')
    if (args.route in ('hover','probe')) != (args.planner=='hold'):
        parser.error('Choose hold for hover/probe and a MINCO planner for routes')
    if args.video and args.count!=1 and not (args.review and args.planner=='dynamic-minco'):
        parser.error('Multi-environment recording is limited to dynamic reviews, camera on slot zero')
    if args.count < 1 or shutil.disk_usage('.').free < 30*1024**3:
        parser.error('Check sample count and disk space')
    folder = args.output / (args.mode + '-' + args.route + datetime.now().strftime('-%H%M%S-%f'))
    folder.mkdir(parents=True)
    write(folder / 'config.json', dict(vars(args), output=str(folder)))
    try:
        if args.planner=='dynamic-minco':
            from research.transport.flight import prepare_trial
            plan = prepare_trial(args,folder)
        else:
            plan = None if args.planner=='hold' else prepare(args,folder)
    except Exception as error:
        if not args.plan_only:
            record_abort(folder,args,f'planning: {error}')
        raise
    if args.plan_only:
        return
    cfg = evaluation_config(args.count, args.video, 'NetTransport', [f'task.sim.dt={args.ms/1000}', f'task.mode={args.mode}'])
    cfg.task.net = args.net
    cfg.task.attachment_profile = args.attachment_profile
    if args.payload_scenarios:
        from omegaconf import open_dict
        with open_dict(cfg.task):
            cfg.task.payload_scenarios = args.payload_scenarios
            cfg.task.observer = args.observer
            cfg.task.sensor_stress = args.sensor_stress
    if args.mode=='loaded':
        cfg.task.target.mass_kg = args.payload_mass
    cfg.task.msd_stiffness = args.stiffness
    cfg.task.msd_damping = args.damping
    if args.video:
        cfg.viewer.resolution = [1920,1080]
        cfg.task.sim.enable_scene_query_support = False
    if args.video and args.count==1:
        origin = np.array([0.,0.,3.2]) if plan is None else plan['knots'][0,0,:3].copy()
        if args.review:
            from research.transport.flight import review_start
            origin,_ = review_start(args,0,origin)
        else:
            origin[:2] += np.random.default_rng(args.base).uniform(-.03,.03,2)
        if args.mode=='loaded':
            origin[2] += .44
        cfg.task.origin = origin.tolist()
    cfg.task.env.max_episode_length = 1125 if plan is None else 875+int(np.ceil(plan['durations'].sum()/.008))
    if args.decay:
        cfg.task.env.max_episode_length = 2000
    app = init_simulation_app(cfg)
    try:
        setup = None
        for batch in range(args.batches):
            if batch:
                if shutil.disk_usage('.').free < 30*1024**3:
                    raise RuntimeError('Low disk space')
                if args.validation_base is not None and batch == args.batches // 2:
                    args.base = args.validation_base
                else:
                    args.base += args.count
                folder = args.output / (args.mode + '-' + args.route + datetime.now().strftime('-%H%M%S-%f'))
                folder.mkdir(parents=True)
                write(folder / 'config.json', dict(vars(args), output=str(folder)))
            setup = fly(cfg, args, folder, plan, setup)
    except BaseException as error:
        record_abort(folder,args,f'simulation: {error}')
        traceback.print_exc()
        raise
    finally:
        app.close()
