"""Record a complete transport episode using the live Isaac camera."""

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from research.common.recording import verify
from research.common.results import outcome
from research.common.runtime import write
from research.transport.evaluation import evaluate
from omni_drones.planning.net_routes import OPEN_FIELD_M


class TransportCamera:
    def __init__(self,env,args,folder,route):
        self.env,self.args = env,args
        self.path = folder/'live.mp4'
        self.route = route
        self.writer = imageio.get_writer(self.path,fps=31.25,codec='libx264',macro_block_size=None,quality=None,
                                         output_params=['-crf','16','-preset','fast','-threads','4'])
        self.ticks = []
        self.clock = env.sim.current_time
        self.font = ImageFont.truetype('DejaVuSans.ttf',24)
        self.score = None
        self.prep = 375 if env.loaded and env.conditioning and not getattr(env,'pickup',False) else 0
        self.horizon = self.prep + env.max_episode_length
        self.case = None
        self.observer = env.cfg.task.get('observer', 'none')
        if env.payload_scenarios is not None:
            from omegaconf import OmegaConf
            self.case = OmegaConf.to_container(env.payload_scenarios[0], resolve=True)
        self.mass = self.case['mass_kg'] if self.case else args.payload_mass
        self.shape = self.case['shape'] if self.case else 'cube'
        self.scene = self.case['id'] if self.case else args.base
        self.initial_payload = env.cube.get_world_poses(clone=True)[0] if env.loaded else None
        self.seated_payload = None
        env.sim.physics_sim_view.update_articulations_kinematic()
        state = [view.get_world_poses(clone=True)[0] for view in (env.group.net_nodes_view,env.group.rope_segs_view)]
        self.frame(-self.prep,False)
        for view,expected in zip((env.group.net_nodes_view,env.group.rope_segs_view),state):
            torch.testing.assert_close(view.get_world_poses()[0],expected,atol=.0002,rtol=0.)
        if env.loaded:
            torch.testing.assert_close(env.cube.get_world_poses()[0], self.initial_payload, atol=.0002, rtol=0.)
        assert abs(env.sim.current_time-self.clock)<1e-7

    def frame(self,tick,failed):
        from omni.isaac.core.utils.viewports import set_camera_view
        env = self.env
        tick += self.prep
        if tick == self.prep and env.loaded and not getattr(env,'pickup',False):
            self.seated_payload = env.cube.get_world_poses()[0][0].tolist()
        first = self.score is None and failed
        if first:
            self.score = tick
        seat = tick == self.prep and self.score is None
        if self.ticks and tick-self.ticks[-1] < 4 and not first and not seat and tick != self.horizon:
            return
        nodes = env.group.net_nodes_view.get_world_poses(clone=False)[0][0]
        net = nodes.mean(0).cpu().numpy()
        focus = net+[0.,0.,.62]
        eye = focus+[2.7,-4.7,1.8]
        if self.route is not None:
            eye = focus+[4.2,-7.2,4.5]
        set_camera_view(eye=eye.tolist(),target=focus.tolist(),camera_prim_path='/OmniverseKit_Persp')
        env.debug_draw.clear()
        if self.route is not None:
            env.debug_draw.segments(self.route[:-1],self.route[1:],color=(.12,.32,.88,1.),size=3.)
        edges = env.net_edges
        env.debug_draw.segments(nodes[edges[:,0]],nodes[edges[:,1]],color=(.25,.67,.78,1.),size=2.5)
        ropes = env.group.rope_segs_view.get_world_poses(clone=False)[0][0]
        drones = env.drone.get_state()[0,:,:3]+env.envs_positions[0]
        strands = torch.cat((nodes[env.group.corner_indices,None],ropes.flip(1),drones[:,None]),dim=1)
        env.debug_draw.segments(strands[:,:-1],strands[:,1:],color=(.96,.69,.36,1.),size=2.)
        if not tick:
            for _ in range(6):
                env.sim.render()
        env.sim.render()
        rgb = env.render('rgb_array').copy()
        assert rgb.shape==(1080,1920,3) and np.ptp(rgb)>0
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((22,933,1100,1060),radius=6,fill=(15,22,31))
        label = f'{self.mass*1000:.0f} g {self.shape}' if env.loaded else 'Empty net'
        method = self.args.method if self.observer == 'none' else f'{self.args.method} {self.observer}'
        draw.text((38,950),f'{self.scene} | {label} | {self.args.route} | {self.args.planner} | {method} | {self.args.ms} ms',font=self.font)
        draw.text((38,985),f'{tick*.008:.3f} s | Net {float(env.net_velocity[0].norm()):.2f} m/s | Tip {float(env.attachment_error[0])*1000:.1f} mm',font=self.font)
        status = 'Empty-net conditioning' if tick < self.prep else 'Live PhysX | 70 x 60 m open field'
        if self.score is not None:
            label = 'Strict score failed' if getattr(env,'pickup',False) else 'Safety failure'
            status = f'{label} at {self.score*.008:.3f} s'
        draw.text((38,1020),status,font=self.font)
        self.writer.append_data(np.asarray(image))
        self.ticks.append(tick)

    def finish(self,result):
        self.writer.close()
        horizon = self.horizon
        elapsed = self.env.sim.current_time-self.clock
        assert abs(elapsed-horizon*.008)<1e-4
        score = self.score if self.score is not None else horizon
        if score > self.prep:
            assert score == self.prep + (result['first_failure'] or self.env.max_episode_length)
        write(self.path.with_suffix('.json'),dict(source='Isaac Sim 4.1 live RTX / PhysX',scene=self.scene,
            route=self.args.route,physics_ms=self.args.ms,controller=self.args.method,planner=self.args.planner,
            net=self.args.net,preload=self.args.preload,mode=self.args.mode,level=self.args.level,
            attachment_profile=self.args.attachment_profile,payload_mass=self.mass,payload_scenario=self.case,
            observer=self.observer,contact_model=self.args.contact_model,load_trim=getattr(self.args,'load_trim','none'),
            variant=self.args.variant,shared_nodes=self.args.shared_nodes,batch_size=self.args.count,slot=0,
            reset_payload=self.initial_payload[0].tolist() if self.initial_payload is not None else None,
            seated_payload=self.seated_payload,conditioning_s=self.prep*.008,
            episode=result,frame_ticks=self.ticks,score_s=score*.008,end_s=elapsed,
            decoded=verify(self.path,self.ticks,score,horizon)))


def record(env, cases, controller, phase, windows, path):
    import omni.usd
    from omni.isaac.core.utils.viewports import set_camera_view
    from pxr import UsdGeom

    case, = cases
    stage = omni.usd.get_context().get_stage()
    UsdGeom.Imageable(stage.GetPrimAtPath(f'{env.envs_prim_paths[0]}/Room/Ceiling')).MakeInvisible()
    clock = env.sim.current_time
    horizon = {'empty': 1550, 'pickup': 1350}.get(phase, env.max_episode_length)
    open_arena = tuple(env.cfg.task.field_size) == OPEN_FIELD_M
    if open_arena:
        reference = env.route_tables[case['route'], :horizon + 1:16, 0].clone() + env.envs_positions[0]
        reference[:, 2] = .022
        field_label = f"OPEN {env.cfg.task.field_size[0]:.0f} x {env.cfg.task.field_size[1]:.0f} m"
    font = ImageFont.truetype('DejaVuSans.ttf', 24)
    ticks = []
    with imageio.get_writer(path, fps=31.25, codec='libx264', macro_block_size=None, quality=None,
                            output_params=['-crf', '15', '-preset', 'fast', '-threads', '4']) as writer:
        def frame(tick, terminal, first_terminal):
            if env.depth_stop[0]:
                raise RuntimeError('Depth hard stop during recording')
            if tick % 4 and not first_terminal and tick != horizon:
                return
            nodes = env.group.net_nodes_view.get_world_poses(clone=False)[0][0]
            net = nodes.mean(0).cpu().numpy()
            payload = env.cube.get_world_poses(clone=False)[0][0].cpu().numpy()
            focus = net + [.4, 0., .85]
            if phase != 'empty':
                focus += .36 * (payload - net)
            eye = focus + ([4.5, -10.5, 4.2] if open_arena else [2.8, -7.8, 1.5])
            eye[2] = min(eye[2], float(env.cfg.task.ceiling_m) - .25)
            set_camera_view(eye=eye.tolist(), target=focus.tolist(), camera_prim_path='/OmniverseKit_Persp')
            env.debug_draw.clear()
            if open_arena:
                env.debug_draw.segments(reference[:-1], reference[1:], color=(.14, .31, .63, 1.), size=3.)
            edges = env.net_edges
            env.debug_draw.segments(nodes[edges[:, 0]], nodes[edges[:, 1]], color=(.25, .67, .78, 1.), size=2.5)
            ropes = env.group.rope_segs_view.get_world_poses(clone=False)[0][0]
            drones = env.drone.get_state()[0, :, :3] + env.envs_positions[0]
            strands = torch.cat((nodes[env.group.corner_indices, None], ropes.flip(1), drones[:, None]), dim=1)
            env.debug_draw.segments(strands[:, :-1], strands[:, 1:], color=(.96, .69, .36, 1.), size=2.)
            if tick == 0:
                np.testing.assert_allclose(net[:2], env.camera_xy, atol=.0002, rtol=0.)
                np.testing.assert_allclose(payload, case['target'], atol=.0002, rtol=0.)
                for _ in range(6):
                    env.sim.render()
                assert env.sim.current_time == clock
            env.sim.render()
            rgb = env.render('rgb_array').copy()
            assert rgb.shape == (1080, 1920, 3) and np.ptp(rgb) > 0
            image = Image.fromarray(rgb)
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((22, 933, 1000, 1060), radius=6, fill=(15, 22, 31))
            draw.text((38, 950), f"{controller.method.upper()} | {phase} | {case['scene']} | {case['shape']} | {case['mass']*1000:.0f} g | {env.dt*1000:.0f} ms", font=font)
            draw.text((38, 985), f'{tick * env.control_dt:.3f} s | Payload speed {float(env.cube_velocity[0].norm()):.2f} m/s', font=font)
            if open_arena:
                draw.text((505, 985), field_label + ' | Blue: planned path', font=font)
            status = 'Supported' if env.segment.active[0] else 'Awaiting support'
            if terminal:
                status = f"Score at {terminal['episode_len'] * env.control_dt:.3f} s | {outcome(terminal)}"
            draw.text((38, 1020), status, font=font)
            writer.append_data(np.asarray(image))
            ticks.append(tick)

        result, = evaluate(env, cases, controller, phase, windows, recording=frame)
    elapsed = env.sim.current_time - clock
    assert abs(elapsed - horizon * env.control_dt) < 1e-4
    score = int(result['episode_len'])
    metadata = dict(outcome=outcome(result), end_s=elapsed, score_s=score * env.control_dt, frame_ticks=ticks,
                    source='Isaac Sim 4.1 live RTX / PhysX', episode=result, physics_ms=env.dt * 1000,
                    field_m=list(env.cfg.task.field_size), ceiling_m=float(env.cfg.task.ceiling_m),
                    decoded=verify(path, ticks, score, horizon))
    write(path.with_suffix('.json'), metadata)
    print('VERIFIED', path.name, metadata['outcome'], flush=True)
    return [result]
