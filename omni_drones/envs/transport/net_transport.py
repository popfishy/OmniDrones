"""Empty, preloaded and continuous pickup flights with the open net."""

import omni.usd
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
import torch
from tensordict import TensorDict

from omni_drones.utils.torch import euler_to_quaternion, quaternion_to_rotation_matrix, quat_rotate
from omni_drones.views import RigidPrimView
from .cube_grid_contact import (carrier_clearance, closest_segment_box, cube_grid_contact, payload_escape,
                                payload_extent, payload_inertia, seat_on_segments)
from .differential_airframe import calibrate_airframe, disable_rotor_joint_drives
from .cube_capture_contract import release_update
from .net_base import _NetBase


class NetTransport(_NetBase):
    control_dt = .008
    _observation_size = 35
    failure_names = ('attachment', 'mesh', 'spacing', 'bounds', 'speed', 'collision', 'invalid', 'support')

    def _design_scene(self):
        self.loaded = self.cfg.task.mode == 'loaded'
        self.pickup = self.cfg.task.get('pickup',False)
        self.payload_scenarios = self.cfg.task.get('payload_scenarios')
        if self.payload_scenarios is not None and (not self.loaded or len(self.payload_scenarios) != self.num_envs):
            raise ValueError('Expected one payload scenario per loaded environment')
        self._spawn_assembly(*self.cfg.task.origin)
        connector = self.cfg.task.attachment_profiles[self.cfg.task.attachment_profile]
        self.group.attachment_stiffness = connector.stiffness
        self.group.attachment_damping = connector.damping
        self.group.attachment_max_force = connector.max_force
        self.allocation_limit = connector.allocation_limit
        stage = omni.usd.get_context().get_stage()
        floor = UsdGeom.Cube.Define(stage, self.template_env_ns + '/Floor')
        floor.CreateSizeAttr(1.)
        floor.AddTranslateOp().Set((0., 0., -.05))
        floor.AddScaleOp().Set((*self.cfg.task.field_size, .1))
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        if self.loaded:
            target = self.cfg.task.target
            cube = UsdGeom.Cube.Define(stage, self.template_env_ns + '/Payload')
            cube.CreateSizeAttr(target.side_m)
            cube.AddTranslateOp().Set(tuple(target.position_m))
            if self.payload_scenarios is not None:
                cube.AddOrientOp().Set(Gf.Quatf(1.))
                cube.AddScaleOp().Set(Gf.Vec3f(1.))
            cube.CreateDisplayColorAttr([(1., .45, .08)])
            prim = cube.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.RigidBodyAPI.Apply(prim)
            mass = UsdPhysics.MassAPI.Apply(prim)
            mass.CreateMassAttr(target.mass_kg)
            mass.CreateCenterOfMassAttr((0., 0., 0.))
            mass.CreateDiagonalInertiaAttr((target.mass_kg * target.side_m**2 / 6,) * 3)
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            body.CreateSleepThresholdAttr(0.)
            body.CreateLinearDampingAttr(0.)
            body.CreateAngularDampingAttr(0.)
            if self.payload_scenarios is not None:
                body.CreateEnableGyroscopicForcesAttr().Set(True)

    def _post_clone(self):
        super()._post_clone()
        disable_rotor_joint_drives(self)
        stage = omni.usd.get_context().get_stage()
        for index, path in enumerate(self.envs_prim_paths):
            if self.enable_viewport and self.group.independent_nodes:
                root = stage.GetPrimAtPath(f'{path}/{self.group.name}_{int(index > 0)}')
                for child in root.GetChildren():
                    assembly = child if child.GetName()=='net' else child.GetChild('rope')
                    if assembly:
                        for body in assembly.GetChildren():
                            if body.HasAPI(UsdPhysics.RigidBodyAPI):
                                PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateSleepThresholdAttr(0.)
                self.group.sensors_prepared = True
            payload = stage.GetPrimAtPath(path + '/Payload')
            assert bool(payload) == self.loaded
            if self.loaded:
                if self.payload_scenarios is not None:
                    case = self.payload_scenarios[index]
                    dimensions = case['dimensions']
                    diagonal = payload_inertia(case)
                    if case['shape'] == 'sphere':
                        payload.SetTypeName('Sphere')
                        UsdGeom.Sphere(payload).CreateRadiusAttr(dimensions[0] / 2)
                        scale = Gf.Vec3f(1.)
                    else:
                        payload.SetTypeName('Cube')
                        UsdGeom.Cube(payload).CreateSizeAttr(1.)
                        scale = Gf.Vec3f(*dimensions)
                    payload.GetAttribute('xformOp:scale').Set(scale)
                    properties = UsdPhysics.MassAPI(payload)
                    properties.CreateMassAttr(case['mass_kg'])
                    properties.CreateDiagonalInertiaAttr(Gf.Vec3f(*diagonal))
                pairs = UsdPhysics.FilteredPairsAPI.Apply(payload).CreateFilteredPairsRel()
                net = stage.GetPrimAtPath(f'{path}/{self.group.name}_{int(index > 0)}/net')
                for child in net.GetChildren():
                    if child.HasAPI(UsdPhysics.CollisionAPI):
                        pairs.AddTarget(child.GetPath())

    def __init__(self, cfg):
        self.shared_nodes = False
        self.contact_model = 'legacy'
        self.contact_factors = (1., 1., 1.)
        self.drone_envelope_radius_m = cfg.task.suspended_differential.envelope_radius_m
        super().__init__(cfg, headless=True)
        self.substeps = round(self.control_dt / self.dt)
        assert abs(self.substeps * self.dt - self.control_dt) < 1e-8 and cfg.sim.substeps == 1
        calibrate_airframe(self)
        self.controller.pos_gain.mul_(self.formation.new_tensor(cfg.task.suspended_differential.position_gain_scale))
        self.group.use_tip_velocity = self.group.record_dynamics = True
        self.group.record_peak_load = True
        self.peaks = self.formation.new_zeros((self.num_envs, 10))
        self.drone.integrate_rotor_force = True
        for coefficient in (self.drone.tau_up, self.drone.tau_down):
            coefficient.copy_(1 - (1 - coefficient).pow(1 / self.substeps))
        self.carrier_com = self.drone.base_link.get_coms()[0].reshape_as(self.formation).to(self.device)
        self.motor_commands = self.formation.new_zeros((self.num_envs, 4, 4))
        self.feedforward = torch.zeros_like(self.formation)
        self.fail = self.contact.new_zeros((self.num_envs, len(self.failure_names)))
        self.start = self.formation.new_zeros((self.num_envs, 3))
        self.start[:, 2] = 3.
        self.reference = self.start.clone()
        self.transport_reference = self.start.new_zeros((self.num_envs, 3, 3))
        self.transport_reference[:, 0] = self.start
        self.ready_tick = 500
        self.payload_offset = torch.zeros_like(self.start)
        self.payload_escape = self.contact.new_zeros((self.num_envs, 2))
        self.payload_clearance = self.start.new_zeros(self.num_envs)
        self.force = torch.zeros_like(self.start)
        self.depth = self.force[:, 0].clone()
        self.support = self.contact.clone()
        self.field = self.start.new_tensor(cfg.task.field_size) / 2
        self.normal_memory = self.start.new_zeros((self.num_envs, len(self.net_edges), 3))
        self.resetting = False
        self.conditioning = self.loaded
        if self.loaded:
            self.cube = RigidPrimView('/World/envs/env_.*/Payload', reset_xform_properties=False,
                                      prepare_contact_sensors=not self.enable_viewport)
            self.cube.initialize()
            self.rotation = self.cube.get_world_poses(clone=True)[1]
            mass = cfg.task.target.mass_kg
            self.payload_mass = self.start.new_full((self.num_envs,), mass)
            self.half_payload = cfg.task.target.side_m / 2
            self.spheres = None
            if self.payload_scenarios is not None:
                tensor = self.start.new_tensor
                cases = self.payload_scenarios
                self.payload_mass = tensor([case['mass_kg'] for case in cases])
                self.half_payload = tensor([list(case['dimensions']) for case in cases])[:, None] / 2
                self.spheres = tensor([case['shape'] == 'sphere' for case in cases]).bool()[:, None]
                self.payload_offset[:, :2] = tensor([list(case['offset']) for case in cases])
                self.rotation = euler_to_quaternion(tensor([list(case['rpy']) for case in cases]))
                diagonal = tensor([payload_inertia(case) for case in cases])
                inverse = self.start.new_full((self.group.n_nodes,),1./self.group.node_mass)
                inverse[self.group.corner_indices] = 1./self.group.corner_mass
                self.contact_impulse = (self.dt,inverse[self.net_edges],self.payload_mass.reciprocal(),diagonal.reciprocal())
                torch.testing.assert_close(self.cube.get_inertias().reshape(-1, 3, 3), diagonal.diag_embed(), atol=1e-7, rtol=0.)
                mass = .2
            torch.testing.assert_close(self.cube.get_masses().flatten(), self.payload_mass, atol=1e-6, rtol=0.)
            if self.pickup:
                self.target_center = tensor([list(case['center']) for case in cases])
                self.launch_velocity = tensor([list(case.get('motion',[0.,0.,0.])) for case in cases])
                self.released = self.support.clone()
                self.hard_stop = self.support.clone()
                self.compensation = -self.payload_mass[:,None]*tensor(cfg.sim.gravity)
                self.compensation[:,2] += self.payload_mass*tensor([case.get('az',0.) for case in cases])
                self.switch_tick = None
                if any('switch_s' in case for case in cases):
                    self.switch_tick = tensor([round(case.get('switch_s',1.e4)/self.dt) for case in cases]).long()
                    self.late_force = self.payload_mass*tensor([case.get('late_az',0.) for case in cases])
                    self.motion_tick = torch.zeros_like(self.switch_tick)
            else:
                self.load_acceleration[..., 2] += mass * abs(cfg.sim.gravity[2]) / (4 * self.controller.mass)

    def _sample_starts(self, ids):
        return self.start[ids, :2]

    def _reset_offset(self, ids, starts):
        return self.start[ids] - self.start.new_tensor(self.cfg.task.origin)

    def _reset_idx(self, ids):
        if self.loaded and len(ids)!=self.num_envs:
            raise ValueError('Preconditioning requires a synchronous batch reset')
        self.conditioning = self.loaded
        self.resetting = True
        self.transport_reference[ids] = 0.
        self.transport_reference[ids,0] = self.start[ids]
        if hasattr(self,'planned_force'):
            self.planned_force[ids] = 0.
        for value in (self.progress_buf, self.fail, self.force, self.depth, self.normal_memory, self.support, self.peaks,
                      self.feedforward, self.motor_commands, self.payload_escape, self.payload_clearance):
            value[ids] = 0
        if self.loaded:
            pos = self.envs_positions[ids] + self.start.new_tensor([0., 0., .2])
            if self.cfg.task.get('forest_preload',False):
                pos[:,:2] += self.start[ids,:2]
            if self.spheres is not None:
                rotation = quaternion_to_rotation_matrix(self.rotation[ids])
                pos[:, 2] = payload_extent(rotation, self.half_payload[ids], self.spheres[ids])[:, 2] + .005
            if self.pickup:
                self.released[ids] = self.hard_stop[ids] = False
                if self.switch_tick is not None:
                    self.motion_tick[ids] = 0
                pos = self.envs_positions[ids] + self.target_center[ids]
            self.cube.set_world_poses(pos, self.rotation[ids], ids)
            initial_velocity = pos.new_zeros((len(ids), 6))
            if self.pickup:
                initial_velocity[:,:3] = self.launch_velocity[ids]
            self.cube.set_velocities(initial_velocity, ids)
        super()._reset_idx(ids)
        self.resetting = False

    def seat_payload(self):
        if self.pickup:
            raise RuntimeError('Pickup must not reposition the suspended object')
        nodes = self.group.net_nodes_view.get_world_poses(clone=True)[0]
        rotation = quaternion_to_rotation_matrix(self.rotation)
        if self.spheres is None:
            pos, clearance = self._seat_cube(nodes, rotation)
        else:
            pos, clearance = seat_on_segments(nodes, self.net_edges, self.payload_offset, rotation,
                                              self.half_payload, self.spheres, self.cfg.task.target.net_line_radius_m)
        if not torch.isfinite(clearance).all() or clearance.abs().max() > .0002:
            raise RuntimeError(f'Invalid initial payload clearance: {clearance.tolist()}')
        self.payload_clearance.copy_(clearance)
        self.cube.set_world_poses(pos, self.rotation)
        self.cube.set_velocities(pos.new_zeros((self.num_envs, 6)))
        self.normal_memory.zero_()
        self.progress_buf.zero_()
        self.conditioning = False
        torch.testing.assert_close(self.cube.get_world_poses()[0], pos, rtol=0., atol=.0002)
        torch.testing.assert_close(quaternion_to_rotation_matrix(self.cube.get_world_poses()[1]),rotation,rtol=0.,atol=.0002)
        return self._compute_state_and_obs()

    def _seat_cube(self, nodes, rotation):
        pos = nodes.mean(1) + self.payload_offset
        def distance_to_box():
            first, second = (nodes[:, self.net_edges] - pos[:, None, None]).unbind(2)
            return closest_segment_box(first @ rotation, second @ rotation, .2)[2].amin(1)
        low = nodes[..., 2].amin(1) + .2
        high = nodes[..., 2].amax(1) + .25
        for _ in range(20):
            pos[:, 2] = (low + high) / 2
            distance = distance_to_box()
            clear = distance > self.cfg.task.target.net_line_radius_m
            high = torch.where(clear, pos[:, 2], high)
            low = torch.where(clear, low, pos[:, 2])
        pos[:, 2] = high
        return pos, distance_to_box()-self.cfg.task.target.net_line_radius_m

    def _reset(self, tensordict=None, **kwargs):
        ids = torch.arange(self.num_envs, device=self.device) if tensordict is None else tensordict['_reset'].flatten().nonzero().flatten()
        self._reset_idx(ids)
        state = self._compute_state_and_obs()
        state['truncated'] = torch.zeros_like(self.contact[:, None])
        return state

    def _apply_control(self):
        if not self.resetting:
            state = self.drone.get_state()[..., :13]
            state[..., 7:10] -= torch.linalg.cross(state[..., 10:13], quat_rotate(state[..., 3:7], self.carrier_com))
            acc = self.load_acceleration + self.feedforward
            self.motor_commands = self.controller.compute(state, self.command_position, self.command_velocity, acc, self.yaw).clamp(-1., 1.)

    def _apply_payload_forces(self):
        reaction = None
        if self.loaded and (self.pickup or not self.conditioning):
            cfg = self.cfg.task.target
            center, quat = self.cube.get_world_poses(clone=False)
            velocity, omega = self.cube.get_velocities(clone=False).split(3, -1)
            nodes = self.group.net_nodes_view.get_world_poses(clone=False)[0]
            speeds = self.group.net_nodes_view.get_velocities(clone=False)[..., :3]
            rotation = quaternion_to_rotation_matrix(quat)
            stiffness, damping, friction = self.contact_factors
            self.force, torque, reaction, depth, upward = cube_grid_contact(
                center, rotation, velocity, omega, nodes, speeds, self.net_edges,
                self.half_payload, cfg.net_line_radius_m, cfg.contact_stiffness_n_m * stiffness, cfg.contact_damping_n_s_m * damping,
                cfg.friction * friction, cfg.contact_max_force_n, self.normal_memory, self.spheres, shared_nodes=self.shared_nodes,
                contact_model=self.contact_model, diagnostics=getattr(self,'segment_samples',None),
                impulse=getattr(self,'contact_impulse',None))
            if self.pickup:
                depth = torch.where(self.hard_stop,0.,depth)
            self.depth = torch.maximum(self.depth, depth)
            if not (torch.isfinite(self.force).all() & torch.isfinite(depth).all()):
                raise RuntimeError('Non-finite contact')
            if self.pickup:
                self.hard_stop |= depth > .045
                if self.enable_viewport and self.hard_stop.any():
                    raise RuntimeError('Contact hard stop during recording')
                first = release_update(self.released,self.force,~self.hard_stop,.04)
                applied = self.released & ~self.hard_stop
                self.force = torch.where(applied[:,None],self.force,0.)
                torque = torch.where(applied[:,None],torque,0.)
                reaction = torch.where(applied[:,None,None],reaction,0.)
                self.fail[:,6] |= self.hard_stop
            elif (depth > .045).any():
                raise RuntimeError(f'Contact hard stop: {depth.tolist()} at {self.progress_buf.tolist()}')
            self.support = upward & (self.force[:, 2] >= cfg.support_threshold_n)
            if self.spheres is not None:
                extent = payload_extent(rotation, self.half_payload, self.spheres)
                escaped = payload_escape(center, extent, nodes, depth, cfg.net_line_radius_m)
                self.payload_escape |= escaped & self.released[:,None] if self.pickup else escaped
                self.fail[:, 7] |= self.payload_escape.any(1)
            applied_force = self.force
            if self.pickup:
                compensation = self.compensation*(~self.released[:,None])
                if self.switch_tick is not None:
                    compensation[:,2] += self.late_force*((self.motion_tick>=self.switch_tick)&~self.released)
                    self.motion_tick += 1
                applied_force = self.force + compensation
                self.contact_samples.append(torch.cat((self.force,depth[:,None],self.support[:,None],first[:,None],
                    speeds.mean(1),nodes.mean(1)-self.envs_positions,center-self.envs_positions,velocity,
                    compensation[:,2:],self.hard_stop[:,None],self.payload_escape,torque),dim=1))
            else:
                self.contact_samples.append(torch.stack((self.force[:,2],upward,self.spacing,depth),dim=-1))
                self.fail[:, 7] |= (self.progress_buf >= self.ready_tick) & ~self.support
            self.cube.apply_forces_and_torques_at_pos(forces=applied_force, torques=torque, is_global=True)
        self.group.apply_net_forces(external_node_forces=reaction)

    def _pre_sim_step(self, tensordict):
        if self.physics_tick == 0:
            self._apply_control()
        else:
            self.drone.get_state()
            nodes, _, ropes, rope_rot = self._link_poses()
            minimum, maximum = self._bounds(self.drone.pos,nodes,ropes,rope_rot)
            speed = self.group.net_nodes_view.get_velocities(clone=False)[..., :3].norm(dim=-1).amax(-1)
            self._check_motion(minimum,maximum,speed,self.drone.vel_w[..., :3].norm(dim=-1).amax(1))
        self.drone.apply_action(self.motor_commands)
        if hasattr(self,'clearance_monitor') and (self.physics_tick or not self.clearance_monitor.count):
            self.clearance_monitor(self)
        self._apply_payload_forces()
        group = self.group
        values = torch.cat((group.relative_tip.norm(dim=-1), group.raw_corner_force,
                            group.edge_error[:, None], group.virtual_force.abs().amax(1, keepdim=True)), -1)
        self.peaks = torch.maximum(self.peaks, values) if self.physics_tick else values
        self.fail[:, 0] |= (self.peaks[:, :4] > self.cfg.task.max_attachment_error).any(1)
        self.fail[:, 1] |= self.peaks[:, 8] > self.cfg.task.max_virtual_edge_error
        self.physics_tick += 1

    def _step(self, tensordict):
        self.physics_tick = 0
        self.contact_samples = []
        result = super()._step(tensordict)
        if hasattr(self,'clearance_monitor'):
            self.clearance_monitor(self)
        return result

    def _update_payload_state(self):
        nodes = self.group.net_nodes_view.get_world_poses(clone=False)[0] - self.envs_positions[:, None]
        self.corners = nodes[:, self.group.corner_indices] - self.net_center[:, None]
        self.net_velocity = self.group.net_nodes_view.get_velocities(clone=False)[..., :3].mean(1)
        self.normal = torch.nn.functional.normalize(torch.linalg.cross(self.corners[:, 2] - self.corners[:, 1],
                                                                      self.corners[:, 3] - self.corners[:, 0]), dim=-1)
        self.normal = torch.where(self.normal[:, 2:] < 0., -self.normal, self.normal)
        self._check_motion(self.current_min,self.current_max,self.net_speed,self.drone_speed)
        self.fail[:, 0] |= self.attachment_error > self.cfg.task.max_attachment_error
        self.fail[:, 1] |= self.virtual_error > self.cfg.task.max_virtual_edge_error

    def _check_motion(self, minimum, maximum, net_speed, drone_speed):
        self.spacing = (self.drone.pos[:, (0, 0, 0, 1, 1, 2)] - self.drone.pos[:, (1, 2, 3, 2, 3, 3)]).norm(dim=-1).amin(1)
        bounds = ((minimum[..., 2].amin(1) < .12) | (maximum[..., 2].amax(1) > self.cfg.task.ceiling_m)
                  | (minimum[..., :2] < -self.field).any((1, 2)) | (maximum[..., :2] > self.field).any((1, 2)))
        if self.loaded and (self.pickup or not self.conditioning):
            center, quat = self.cube.get_world_poses(clone=False)
            self.payload = center - self.envs_positions
            self.velocity = self.cube.get_velocities(clone=False)[:, :3]
            matrix = quaternion_to_rotation_matrix(quat)
            local = (self.drone.pos - self.payload[:, None]) @ matrix
            if self.spheres is None:
                extent = matrix.abs().sum(-1) * self.half_payload
                clearance = (local.abs() - self.half_payload).clamp_min(0.).norm(dim=-1)
            else:
                extent = payload_extent(matrix, self.half_payload, self.spheres)
                clearance = carrier_clearance(local, self.half_payload, self.spheres)
            bounds |= ((self.payload[:, 2] <= extent[:, 2]) | (self.payload[:, 2] + extent[:, 2] >= self.cfg.task.ceiling_m)
                       | ((self.payload[:, :2].abs() + extent[:, :2]) >= self.field).any(-1))
            self.fail[:, 5] |= clearance.amin(1) < self.drone_envelope_radius_m
        else:
            self.payload, self.velocity = self.net_center, self.net_velocity
        self.fail[:, 2:5] |= torch.stack((self.spacing < .6, bounds, (net_speed > 12.) | (drone_speed > 8.)),dim=1)
        self.fail[:, 6] |= ~(torch.isfinite(minimum).all((1,2)) & torch.isfinite(maximum).all((1,2))
                             & torch.isfinite(net_speed) & torch.isfinite(drone_speed) & torch.isfinite(self.payload).all(1))

    def _shared_observation(self):
        return self.reference - self.net_center

    def _compute_reward_and_done(self):
        self.fail[:, 6] |= ~self.finite | ~torch.isfinite(self.payload).all(-1)
        failed = self.fail.any(1, keepdim=True)
        timeout = self.progress_buf[:, None] >= self.max_episode_length
        return TensorDict({'done': failed | timeout, 'terminated': failed, 'truncated': timeout,
                           'agents': {'reward': self.formation.new_zeros((self.num_envs, 4, 1))}}, self.batch_size)
