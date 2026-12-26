"""Free transport with an optional gravity-driven payload, without a pickup phase."""

import omni.usd
from pxr import PhysxSchema, UsdGeom, UsdPhysics
import torch
from tensordict import TensorDict

from omni_drones.utils.torch import quaternion_to_rotation_matrix, quat_rotate
from omni_drones.views import RigidPrimView
from .cube_grid_contact import cube_grid_contact, closest_segment_box
from .differential_airframe import calibrate_airframe, disable_rotor_joint_drives
from .net_base import _NetBase


class NetTransport(_NetBase):
    control_dt = .008
    _observation_size = 35
    failure_names = ('attachment', 'mesh', 'spacing', 'bounds', 'speed', 'collision', 'invalid', 'support')

    def _design_scene(self):
        self.loaded = self.cfg.task.mode == 'loaded'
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
                pairs = UsdPhysics.FilteredPairsAPI.Apply(payload).CreateFilteredPairsRel()
                net = stage.GetPrimAtPath(f'{path}/{self.group.name}_{int(index > 0)}/net')
                for child in net.GetChildren():
                    if child.HasAPI(UsdPhysics.CollisionAPI):
                        pairs.AddTarget(child.GetPath())

    def __init__(self, cfg):
        self.shared_nodes = False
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
            torch.testing.assert_close(self.cube.get_masses(), torch.full_like(self.cube.get_masses(), mass))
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
                      self.feedforward, self.motor_commands):
            value[ids] = 0
        if self.loaded:
            pos = self.envs_positions[ids] + self.start.new_tensor([0., 0., .2])
            self.cube.set_world_poses(pos, self.rotation[ids], ids)
            self.cube.set_velocities(pos.new_zeros((len(ids), 6)), ids)
        super()._reset_idx(ids)
        self.resetting = False

    def seat_payload(self):
        nodes = self.group.net_nodes_view.get_world_poses(clone=True)[0]
        pos = nodes.mean(1) + self.payload_offset
        rotation = quaternion_to_rotation_matrix(self.rotation)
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
        clearance = distance_to_box()-self.cfg.task.target.net_line_radius_m
        if clearance.abs().max()>.0002:
            raise RuntimeError(f'Invalid initial payload clearance: {clearance.tolist()}')
        self.cube.set_world_poses(pos, self.rotation)
        self.cube.set_velocities(pos.new_zeros((self.num_envs, 6)))
        self.normal_memory.zero_()
        self.progress_buf.zero_()
        self.conditioning = False
        torch.testing.assert_close(self.cube.get_world_poses()[0], pos, rtol=0., atol=.0002)
        torch.testing.assert_close(quaternion_to_rotation_matrix(self.cube.get_world_poses()[1]),rotation,rtol=0.,atol=.0002)
        return self._compute_state_and_obs()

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
        if self.loaded and not self.conditioning:
            cfg = self.cfg.task.target
            center, quat = self.cube.get_world_poses(clone=False)
            velocity, omega = self.cube.get_velocities(clone=False).split(3, -1)
            nodes = self.group.net_nodes_view.get_world_poses(clone=False)[0]
            speeds = self.group.net_nodes_view.get_velocities(clone=False)[..., :3]
            self.force, torque, reaction, depth, upward = cube_grid_contact(
                center, quaternion_to_rotation_matrix(quat), velocity, omega, nodes, speeds, self.net_edges,
                cfg.side_m / 2, cfg.net_line_radius_m, cfg.contact_stiffness_n_m, cfg.contact_damping_n_s_m,
                cfg.friction, cfg.contact_max_force_n, self.normal_memory,shared_nodes=self.shared_nodes)
            self.depth = torch.maximum(self.depth, depth)
            if not (torch.isfinite(self.force).all() & torch.isfinite(depth).all() & (depth <= .045).all()):
                raise RuntimeError(f'Contact hard stop: {depth.tolist()} at {self.progress_buf.tolist()}')
            self.support = upward & (self.force[:, 2] >= cfg.support_threshold_n)
            self.contact_samples.append(torch.stack((self.force[:,2],upward,self.spacing,depth),dim=-1))
            self.fail[:, 7] |= (self.progress_buf >= self.ready_tick) & ~self.support
            self.cube.apply_forces_and_torques_at_pos(forces=self.force, torques=torque, is_global=True)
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
        return super()._step(tensordict)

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
        if self.loaded and not self.conditioning:
            center, quat = self.cube.get_world_poses(clone=False)
            self.payload = center - self.envs_positions
            self.velocity = self.cube.get_velocities(clone=False)[:, :3]
            matrix = quaternion_to_rotation_matrix(quat)
            extent = matrix.abs().sum(-1) * .2
            bounds |= ((self.payload[:, 2] <= extent[:, 2]) | (self.payload[:, 2] + extent[:, 2] >= self.cfg.task.ceiling_m)
                       | ((self.payload[:, :2].abs() + extent[:, :2]) >= self.field).any(-1))
            local = (self.drone.pos - self.payload[:, None]) @ matrix
            self.fail[:, 5] |= (local.abs() - .2).clamp_min(0.).norm(dim=-1).amin(1) < self.drone_envelope_radius_m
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
