"""Four-carrier handling of an inert test cube on an open net."""

import math

import numpy as np
import omni.usd
from pxr import PhysxSchema, UsdGeom, UsdPhysics
from tensordict import TensorDict
import torch

from omni_drones.utils.torch import quat_rotate, quaternion_to_rotation_matrix
from omni_drones.views import RigidPrimView

from .cube_capture_contract import SupportSegment, high_speed_success, release_update
from .cube_grid_contact import cube_grid_contact
from .differential_airframe import calibrate_airframe, disable_rotor_joint_drives
from .net_base import _NetBase
from .rope_grid_contact import grid_clearance
from omni_drones.planning.net_trajectory import NetTrajectory
from omni_drones.planning.timed_trajectory import formation_profile


class NetCaptureCube(_NetBase):
    spheres = None
    control_dt = .008
    _observation_size = 73
    reward_terms = ('tracking', 'approach', 'safety', 'smoothness', 'support', 'transport', 'recovery', 'terminal')
    failure_terms = ('below', 'side', 'floor', 'carrier_cube', 'spacing', 'attachment', 'mesh', 'bounds', 'speed', 'invalid')
    _extra_stats = ('first_contact_s', 'contact_speed_m_s', 'over_face', 'peak_depth_m', 'peak_contact_n',
                    'support_s', 'transport_m', 'best_support_s', 'best_transport_m', 'recovery_s',
                    'best_recovery_s', 'interruptions', 'high_speed_complete', 'minimum_spacing_m',
                    'peak_attachment_m', 'terminal_error_m', 'net_tilt_deg') + tuple(
                        f'{prefix}_{name}' for prefix, terms in (('reward', reward_terms), ('fail', failure_terms))
                        for name in terms)

    def __init__(self, cfg, headless):
        self.airframe = cfg.task.suspended_differential
        self.drone_envelope_radius_m = self.airframe.envelope_radius_m
        self.target_cfg = cfg.task.target
        self.assessment = cfg.task.assessment
        self.half_cube = self.target_cfg.side_m / 2
        self.improved_reward = cfg.task.get('improved_reward', False)
        super().__init__(cfg, headless)
        self.substeps = round(self.control_dt / self.dt)
        if cfg.sim.substeps != 1 or not math.isclose(self.substeps * self.dt, self.control_dt):
            raise ValueError('Use an integral number of physics steps per 8 ms control period')
        calibrate_airframe(self)
        self.controller.pos_gain.mul_(self.controller.pos_gain.new_tensor(self.airframe.position_gain_scale))
        self.group.use_tip_velocity = True
        self.drone.integrate_rotor_force = True
        for coefficient in (self.drone.tau_up, self.drone.tau_down):
            coefficient.copy_(1 - (1 - coefficient).pow(1 / self.substeps))
        self.cube = RigidPrimView('/World/envs/env_.*/CaptureCube', reset_xform_properties=False)
        self.cube.initialize()
        _, self.initial_rotation = self.cube.get_world_poses(clone=True)
        self.initial_cube = self.formation.new_tensor(self.target_cfg.position_m)
        self.fixed_targets = None
        self.fixed_offsets = None
        self.resetting = False
        self.physics_tick = 0
        self.probe = None
        self.gravity_comp = -self.formation.new_tensor(cfg.sim.gravity) * self.target_cfg.mass_kg
        self.cube_position = self.formation.new_zeros((self.num_envs, 3))
        self.cube_rotation = self.initial_rotation.clone()
        self.cube_velocity = self.cube_position.clone()
        self.cube_omega = self.cube_position.clone()
        self.contact_force = self.cube_position.clone()
        self.net_velocity = self.cube_position.clone()
        self.corners = torch.zeros_like(self.formation)
        self.feedforward = torch.zeros_like(self.formation)
        self.residual = torch.zeros_like(self.formation)
        self.residual_rate = torch.zeros_like(self.formation)
        self.entry_normal = (self.formation.new_zeros((self.num_envs, len(self.net_edges), 3))
                             if cfg.task.get('retain_entry_normal', False) else None)
        self.motor_commands = self.formation.new_zeros((self.num_envs, 4, 4))
        self.reward_totals = self.formation.new_zeros((self.num_envs, len(self.reward_terms)))
        self.failures = self.formation.new_zeros((self.num_envs, len(self.failure_terms)), dtype=torch.bool)
        self.field_half = self.formation.new_tensor(cfg.task.field_size) / 2
        self.carrier_com = self.drone.base_link.get_coms()[0].reshape_as(self.formation).to(self.device)
        self.route = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        grid = torch.arange(self.group.n_nodes, device=self.device).reshape(6, 6)
        self.cells = torch.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]), dim=-1).reshape(-1, 4)
        cfg_ref = cfg.task.trajectory
        self.position_gain = self.formation.new_tensor(cfg_ref.center_position_gain)
        self.velocity_gain = self.formation.new_tensor(cfg_ref.center_velocity_gain)
        self.correction_limit = self.formation.new_tensor(cfg_ref.center_max_correction_m)
        self.residual_scale = self.formation.new_tensor(cfg_ref.residual_position_m)
        self.residual_alpha = -math.expm1(-self.control_dt / cfg_ref.residual_filter_s)
        self.nominal_drone_offset = self.hover_position[..., 2].mean(1) - cfg_ref.initial_height_m
        self.set_routes([cfg.task])
        self.first_contact = self.formation.new_zeros(self.num_envs)
        self.segment = SupportSegment(self.first_contact)
        self.recovery_ready = self.contact.clone()
        self.released = self.contact.clone()
        self.over_face = self.contact.clone()
        self.seen_above = self.contact.clone()
        for name in ('contact_speed', 'peak_depth', 'peak_force', 'best_support', 'best_transport', 'best_recovery',
                     'minimum_spacing', 'peak_attachment'):
            setattr(self, name, self.first_contact.clone())

    def _design_scene(self):
        self._spawn_assembly()
        stage = omni.usd.get_context().get_stage()
        length, width = self.cfg.task.field_size
        for name, height in (('Floor', -.05), ('Ceiling', self.cfg.task.ceiling_m + .05)):
            slab = UsdGeom.Cube.Define(stage, f'{self.template_env_ns}/Room/{name}')
            slab.CreateSizeAttr(1.)
            slab.AddTranslateOp().Set((0., 0., height))
            slab.AddScaleOp().Set((length, width, .1))
            slab.CreateDisplayColorAttr([(.40, .48, .54)])
            UsdPhysics.CollisionAPI.Apply(slab.GetPrim())
        cube = UsdGeom.Cube.Define(stage, f'{self.template_env_ns}/CaptureCube')
        cube.CreateSizeAttr(self.target_cfg.side_m)
        cube.AddTranslateOp().Set(tuple(self.target_cfg.position_m))
        cube.CreateDisplayColorAttr([(1., .52, .12)])
        prim = cube.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.CollisionAPI.Apply(prim)
        properties = UsdPhysics.MassAPI.Apply(prim)
        properties.CreateMassAttr(self.target_cfg.mass_kg)
        properties.CreateCenterOfMassAttr((0., 0., 0.))
        properties.CreateDiagonalInertiaAttr((self.target_cfg.mass_kg * self.target_cfg.side_m**2 / 6,) * 3)
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        body.CreateSleepThresholdAttr(0.)
        body.CreateLinearDampingAttr(0.)
        body.CreateAngularDampingAttr(0.)

    def _post_clone(self):
        super()._post_clone()
        disable_rotor_joint_drives(self)
        stage = omni.usd.get_context().get_stage()
        for path in self.envs_prim_paths:
            cube_path = f'{path}/CaptureCube'
            prim = stage.GetPrimAtPath(cube_path)
            group_index = int(path != self.template_env_ns)
            filtered = UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel()
            for index in range(self.group.num_drones):
                for segment in range(self.group.rope_links):
                    location = f'{path}/{self.group.name}_{group_index}/tether_{index}/rope/seg_{segment}'
                    capsule = UsdGeom.Capsule.Get(stage, location)
                    if not self.enable_viewport:
                        continue
                    radius = float(self.cfg.task.tether_visual_radius_m)
                    capsule.CreatePurposeAttr(UsdGeom.Tokens.guide)
                    thin = UsdGeom.Capsule.Define(stage, f'{location}/ThinTether')
                    thin.CreateRadiusAttr(radius)
                    thin.CreateHeightAttr(capsule.GetHeightAttr().Get() + 2 * (self.group.rope_link_radius - radius))
                    thin.CreateAxisAttr(capsule.GetAxisAttr().Get())
                    thin.CreateDisplayColorAttr(capsule.GetDisplayColorAttr().Get())
            for child in stage.GetPrimAtPath(f'{path}/{self.group.name}_{group_index}/net').GetChildren():
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    filtered.AddTarget(child.GetPath())

    def set_routes(self, tasks):
        times = np.arange(self.max_episode_length + 1) * self.control_dt
        curves = [NetTrajectory(task) for task in tasks]
        if any(curve.times[-1] >= times[-1] for curve in curves):
            raise ValueError('Each route must leave time for recovery')
        self.route_tables = self.formation.new_tensor(np.stack([curve.sample(times) for curve in curves]))
        gains = [float(task.trajectory.get('residual_gain', 1.)) for task in tasks]
        if not all(0. < gain <= 1. for gain in gains):
            raise ValueError('Position residual gains must be positive and at most one')
        self.route_gains = self.formation.new_tensor(gains)[:, None, None]
        base = self.formation[0].cpu().numpy()
        self.route_formations = self.formation.new_tensor(np.stack([curve.formation(times, base) for curve in curves]))
        self.alignment = self.formation.new_zeros((len(tasks), len(times), 3, 3))
        self.initial_displacement = self.formation.new_zeros((self.num_envs, 3))
        for index, (task, curve) in enumerate(zip(tasks, curves)):
            cfg = task.trajectory
            mid = curve.mid
            if 'alignment_gain' in cfg:
                ramp = formation_profile(times, (mid - 3., mid - .8), (mid + .8, mid + 3.), .5)
                ramp[:, 0] -= 1.
                self.alignment[index] = self.formation.new_tensor(-2 * ramp[:, :, None] * np.array(cfg.alignment_gain))
            if 'brake_bias_m' in cfg:
                limits = np.array(cfg.get('brake_window_s', [.35, 1.75, 2.6, 4.8])) + mid
                if limits[-1] >= curve.times[-1]:
                    raise ValueError('Braking bias must end before the reference ends')
                pulse = formation_profile(times, limits[:2], limits[2:], .5)
                pulse[:, 0] -= 1.
                offsets = np.asarray(cfg.brake_bias_m)[None, None, :] * base[None, :, :1] / .625
                self.route_formations[index] += self.formation.new_tensor(-2 * pulse[:, :, None, None] * offsets)
        self.route_mid = self.formation.new_tensor([curve.mid for curve in curves])
        self.route_end = self.formation.new_tensor([curve.times[-1] for curve in curves])
        self.height_offset = (self.template_nodes[..., 2].mean() - self.template_drones[..., 2].mean() +
                              self.hover_position[..., 2].mean() - self.route_tables[0, 0, 0, 2])
        phase = self.formation.new_tensor(times / self.airframe.altitude_ramp_s).clamp_max(1.)
        self.route_tables[:, :, 0, 2] += self.height_offset * (1 - phase**3 * (10 - 15 * phase + 6 * phase**2))
        self.route_tables[:, :, 1, 2] -= self.height_offset * 30 * phase**2 * (1 - phase)**2 / self.airframe.altitude_ramp_s
        self.route_tables[:, :, 2, 2] -= self.height_offset * 60 * phase * (1 - phase) * (1 - 2 * phase) / self.airframe.altitude_ramp_s**2

    def _sample_starts(self, ids):
        if self.fixed_offsets is None:
            task = self.cfg.task
            jitter = self.formation.new_tensor([task.start_x_jitter, task.start_y_jitter])
            offset = (2 * torch.rand((len(ids), 2), device=self.device) - 1) * jitter
        else:
            offset = self.fixed_offsets[ids]
        return self.route_tables[self.route[ids], 0, 0, :2] + offset

    def _reset(self, tensordict=None, **kwargs):
        ids = torch.arange(self.num_envs, device=self.device) if tensordict is None else (
            tensordict['_reset'].reshape(-1).nonzero().flatten())
        self._reset_idx(ids)
        result = self._compute_state_and_obs()
        result['truncated'] = torch.zeros_like(self.reset_pending[:, None])
        return result

    def _reset_idx(self, ids):
        if not len(ids):
            return
        positions = self.initial_cube if self.fixed_targets is None else self.fixed_targets[ids]
        self.cube.set_world_poses(self.envs_positions[ids] + positions, self.initial_rotation[ids], ids)
        self.cube.set_velocities(self.formation.new_zeros((len(ids), 6)), ids)
        self.initial_displacement[ids] = positions - self.initial_cube
        self.segment.reset(ids)
        if self.entry_normal is not None:
            self.entry_normal[ids] = 0.
        for name in ('first_contact', 'released', 'over_face', 'seen_above', 'recovery_ready', 'contact_speed', 'peak_depth', 'peak_force',
                     'best_support', 'best_transport', 'best_recovery', 'peak_attachment', 'failures', 'contact_force',
                     'feedforward', 'residual', 'residual_rate', 'motor_commands', 'reward_totals', 'progress_buf'):
            getattr(self, name)[ids] = 0
        self.minimum_spacing[ids] = torch.inf
        self.resetting = True
        try:
            super()._reset_idx(ids)
        finally:
            self.resetting = False

    def _apply_control(self):
        if self.resetting:
            return
        state = self.drone.get_state()[..., :13]
        arm = quat_rotate(state[..., 3:7], self.carrier_com)
        state[..., 7:10] -= torch.linalg.cross(state[..., 10:13], arm)
        acceleration = self.load_acceleration + self.feedforward
        carrier = self.cfg.task.carrier
        if carrier.anti_sway:
            corners = self.group.corner_indices
            nodes = self.group.net_nodes_view.get_world_poses(clone=False)[0][:, corners]
            velocity = self.group.net_nodes_view.get_velocities(clone=False)[:, corners, :3]
            correction = (carrier.anti_sway_position_gain * (nodes - self.envs_positions[:, None] - state[..., :3])
                          + carrier.anti_sway_velocity_gain * (velocity - state[..., 7:10])
                          + carrier.horizontal_feedforward * self.command_velocity)
            acceleration[..., :2] += correction[..., :2]
        commands = self.controller.compute(state, self.command_position, self.command_velocity, acceleration, self.yaw)
        self.motor_commands = commands.nan_to_num(nan=-1.).clamp(-1., 1.)

    def _step(self, tensordict):
        self.physics_tick = 0
        return super()._step(tensordict)

    def _reference(self, step):
        return self.route_tables[self.route, step] + self.alignment[self.route, step] * self.initial_displacement[:, None]

    def _pre_sim_step(self, tensordict):
        if self.physics_tick == 0:
            step = (self.progress_buf.long() + 1).clamp_max(self.max_episode_length)
            position, velocity, acceleration = self._reference(step).unbind(1)
            offsets, rate, curvature = self.route_formations[self.route, step].unbind(1)
            self.last_action = tensordict['agents', 'action'].nan_to_num().clamp(-1., 1.)
            requested = self.last_action * self.residual_scale * self.route_gains[self.route]
            adjustment = self.residual_alpha * (requested - self.residual)
            self.residual += adjustment
            self.residual_rate = adjustment / self.control_dt
            correction = self.position_gain * (position - self.net_center) + self.velocity_gain * (velocity - self.net_velocity)
            command = position + correction.clamp(-self.correction_limit, self.correction_limit)
            command[:, 2] += self.nominal_drone_offset
            self.command_position[:] = command[:, None] + offsets + self.residual
            self.command_velocity[:] = velocity[:, None] + rate + self.residual_rate
            self.feedforward[:] = acceleration[:, None] + curvature
            self._apply_control()
        else:
            self.drone.get_state()
        self.drone.apply_action(self.motor_commands)
        self._apply_payload_forces()
        self.physics_tick += 1

    def _apply_payload_forces(self):
        center, quat = self.cube.get_world_poses(clone=False)
        rotation = quaternion_to_rotation_matrix(quat)
        velocity, omega = self.cube.get_velocities(clone=False).split(3, dim=-1)
        nodes, _ = self.group.net_nodes_view.get_world_poses(clone=False)
        node_velocity = self.group.net_nodes_view.get_velocities(clone=False)[..., :3]
        cfg = self.target_cfg
        force, torque, reaction, depth, upward = cube_grid_contact(
            center, rotation, velocity, omega, nodes, node_velocity, self.net_edges, self.half_cube,
            cfg.net_line_radius_m, cfg.contact_stiffness_n_m, cfg.contact_damping_n_s_m, cfg.friction, cfg.contact_max_force_n,
            self.entry_normal, self.spheres)
        valid = self._contact_valid(force, velocity, depth)
        first = release_update(self.released, force, valid, self.assessment.contact_threshold_n)
        stamp = self.progress_buf * self.control_dt + (self.physics_tick + 1) * self.dt
        self.first_contact.copy_(torch.where(first, stamp, self.first_contact))
        net_velocity = node_velocity.mean(1)
        self.contact_speed.copy_(torch.where(first, net_velocity.norm(dim=-1), self.contact_speed))
        self.contact_force = torch.where(valid[:, None], force, 0.)
        self.peak_force.copy_(torch.maximum(self.peak_force, self.contact_force.norm(dim=-1)))
        self.peak_depth.copy_(torch.maximum(self.peak_depth, torch.where(valid, depth, 0.)))
        supporting = self.released & upward & valid & (self.contact_force[:, 2] >= cfg.support_threshold_n)
        self.recovery_ready &= supporting
        self.segment.update(supporting, torch.column_stack((nodes[..., 0].mean(1), center[:, 0])), 1)
        self.best_support.copy_(torch.maximum(self.best_support, self.segment.steps * self.dt))
        self.best_transport.copy_(torch.maximum(self.best_transport, self.segment.transport))
        compensation = (~self.released & valid)[:, None] * self.gravity_comp
        self.cube.apply_forces_and_torques_at_pos(forces=self.contact_force + compensation,
            torques=torch.where(valid[:, None], torque, 0.), is_global=True)
        self.group.apply_net_forces(external_node_forces=torch.where(valid[:, None, None], reaction, 0.))
        extent = self._target_extent(rotation)
        self._drop_events(center, extent, nodes, depth)
        self.failures[:, 9] |= ~valid
        if self.probe is not None:
            self.probe(center, rotation, velocity, omega, nodes, node_velocity, self.contact_force,
                       torque, reaction, depth, compensation)

    def _contact_valid(self, force, velocity, depth):
        return torch.isfinite(force).all(1) & torch.isfinite(velocity).all(1)

    def _target_extent(self, rotation):
        if self.spheres is None:
            return self.half_cube * rotation.abs().sum(-1)
        return torch.where(self.spheres, self.half_cube[:, 0], (rotation.abs() * self.half_cube).sum(-1))

    def _drop_events(self, center, extent, nodes, depth):
        radius = self.target_cfg.net_line_radius_m
        low, high = center - extent, center + extent
        minimum, maximum = nodes.amin(1), nodes.amax(1)
        detached = self.released & (depth <= 0.)
        self.failures[:, 0] |= detached & (high[:, 2] < minimum[:, 2] - radius)
        outside = ((low[:, :2] > maximum[:, :2] + radius) | (high[:, :2] < minimum[:, :2] - radius)).any(1)
        self.failures[:, 1] |= detached & outside & (high[:, 2] < maximum[:, 2] - radius)
        self.failures[:, 2] |= self.released & (low[:, 2] <= .001)

    def _update_payload_state(self):
        center, self.cube_rotation = self.cube.get_world_poses(clone=False)
        self.cube_position = center - self.envs_positions
        self.cube_velocity, self.cube_omega = self.cube.get_velocities(clone=False).split(3, dim=-1)
        rotation = quaternion_to_rotation_matrix(self.cube_rotation)
        nodes = self.group.net_nodes_view.get_world_poses(clone=False)[0] - self.envs_positions[:, None]
        self.net_velocity = self.group.net_nodes_view.get_velocities(clone=False)[..., :3].mean(1)
        self.corners = nodes[:, self.group.corner_indices] - self.net_center[:, None]
        across = self.corners[:, 1] + self.corners[:, 3] - self.corners[:, 0] - self.corners[:, 2]
        along = self.corners[:, 2] + self.corners[:, 3] - self.corners[:, 0] - self.corners[:, 1]
        normal = torch.linalg.cross(across, along, dim=-1)
        self.net_tilt = torch.atan2(normal[:, :2].norm(dim=1), normal[:, 2].abs()).rad2deg()
        clearance, inside = grid_clearance(self.cube_position, nodes, self.cells)
        self.seen_above |= inside & (clearance > .002) & ~self.reset_pending
        self.over_face |= self.seen_above & inside & (clearance < -.002) & ~self.reset_pending
        self.spacing = (self.drone.pos[:, (0, 0, 0, 1, 1, 2)] - self.drone.pos[:, (1, 2, 3, 2, 3, 3)]).norm(dim=-1).amin(1)
        delta = (self.drone.pos - self.cube_position[:, None]) @ rotation
        clearance = (delta.abs() - self.half_cube).clamp_min(0.).norm(dim=-1)
        if self.spheres is not None:
            clearance = torch.where(self.spheres, delta.norm(dim=-1) - self.half_cube[..., 0], clearance)
        overlap = clearance.amin(1) < self.drone_envelope_radius_m
        extent = self._target_extent(rotation)
        cube_outside = ((self.cube_position[:, :2].abs() + extent[:, :2]) > self.field_half).any(1)
        bounds = (cube_outside | (self.cube_position[:, 2] + extent[:, 2] >= self.cfg.task.ceiling_m) |
                  (self.current_min[..., 2].amin(1) < .12) | (self.current_max[..., 2].amax(1) > self.cfg.task.ceiling_m) |
                  (self.current_min[..., :2].amin(1) < -self.field_half).any(1) |
                  (self.current_max[..., :2].amax(1) > self.field_half).any(1))
        self.failures[:, 2] |= (self.cube_position[:, 2] - extent[:, 2] <= .001) & self.released
        self.failures[:, 3:9] |= torch.column_stack((overlap, self.spacing < self.assessment.min_spacing_m,
            self.attachment_error > self.cfg.task.max_attachment_error, self.virtual_error > self.cfg.task.max_virtual_edge_error,
            bounds, (self.net_speed > 12.) | (self.drone_speed > 8.))) & ~self.reset_pending[:, None]

    def _shared_observation(self):
        step = self.progress_buf.long().clamp_max(self.max_episode_length)
        position, velocity, acceleration = self._reference(step).unbind(1)
        return torch.cat((position - self.net_center, velocity - self.net_velocity, acceleration / 4,
            (self.cube_position - self.net_center).clamp(-2., 2.), self.cube_velocity - self.net_velocity,
            self.corners.flatten(1), self.cube_rotation[:, :1].abs(), self.cube_rotation[:, :1].sign() * self.cube_rotation[:, 1:],
            self.cube_omega, self.contact_force / 6., self.net_tilt[:, None] / 45., self.segment.transport[:, None],
            self.released[:, None], self.segment.active[:, None]), dim=1)

    def _compute_reward_and_done(self):
        cfg = self.assessment
        step = self.progress_buf.long().clamp_max(self.max_episode_length)
        seconds = self.progress_buf * self.control_dt
        position, velocity = self._reference(step)[:, :2].unbind(1)
        end_error = (self.net_center - self.route_tables[self.route, -1, 0]).norm(dim=1)
        ready = ((self.segment.steps * self.dt >= cfg.support_seconds) & (self.segment.transport >= cfg.transport_distance_m)
                 & ((self.cube_velocity - self.net_velocity).norm(dim=1) <= cfg.recovery_relative_speed_m_s)
                 & (self.net_velocity.norm(dim=1) <= cfg.recovery_net_speed_m_s) & (self.net_tilt <= cfg.recovery_tilt_deg)
                 & (end_error <= cfg.terminal_position_error_m))
        self.segment.recover(ready, self.recovery_ready.long() * self.substeps)
        self.recovery_ready.copy_(ready & self.segment.active)
        recovery = self.segment.recovery_steps * self.dt
        recovery_delta = (recovery.clamp_max(cfg.recovery_seconds) - self.best_recovery.clamp_max(cfg.recovery_seconds)).clamp_min(0.)
        self.best_recovery.copy_(torch.maximum(self.best_recovery, recovery))
        self.minimum_spacing.copy_(torch.minimum(self.minimum_spacing, self.spacing))
        self.peak_attachment.copy_(torch.maximum(self.peak_attachment, self.attachment_error))
        self.failures[:, 9] |= ~self.finite
        failure = self.failures.any(1)
        success = ~failure & (recovery >= cfg.recovery_seconds) & (seconds >= self.route_end[self.route])
        timeout = ~failure & ~success & (step >= self.max_episode_length)
        terminal = failure | success | timeout
        support, transport = self.segment.credit(self.dt, cfg.support_seconds, cfg.transport_distance_m, self.improved_reward)
        near = (1 - (seconds - self.route_mid[self.route]).abs() / 1.5).clamp_min(0.)
        rewards = torch.column_stack((
            -.15 * self.control_dt * ((position - self.net_center).square().sum(1) + .5 * (velocity - self.net_velocity).square().sum(1)).clamp_max(4.),
            -self.control_dt * near * (self.cube_position - self.net_center).norm(dim=1).clamp_max(2.) * ~self.released,
            -self.control_dt * ((.8 - self.spacing) / .2).clamp(0., 2.).square()
            -3 * self.control_dt * ((self.attachment_error - .09) / .03).clamp(0., 2.).square(),
            -.02 * self.control_dt * self.residual_rate.square().mean((1, 2)), support, transport,
            5 * recovery_delta / cfg.recovery_seconds, torch.where(success, 25., -25.) * terminal,
        )).nan_to_num(nan=0., posinf=0., neginf=0.)
        self.reward_totals += rewards
        reward = rewards.sum(1)
        self.stats['return'] += reward[:, None]
        values = dict(episode_len=self.progress_buf, stage_success=success, failure=failure | timeout,
                      contact=self.released, invalid_crossing=self.over_face, unstable=failure, timeout=timeout,
                      attachment_error=self.attachment_error, net_x=self.net_center[:, 0])
        extras = (self.first_contact, self.contact_speed, self.over_face, self.peak_depth, self.peak_force,
                  self.segment.steps * self.dt, self.segment.transport, self.best_support, self.best_transport,
                  recovery, self.best_recovery, self.segment.interruptions, high_speed_success(success, self.contact_speed, cfg.high_speed_m_s),
                  self.minimum_spacing, self.peak_attachment, end_error, self.net_tilt, *self.reward_totals.unbind(1), *self.failures.unbind(1))
        for name, value in (*values.items(), *zip(self._extra_stats, extras)):
            self.stats[name][:, 0] = value.nan_to_num() if value.is_floating_point() else value
        return TensorDict({'agents': {'reward': reward[:, None, None].expand(-1, 4, 1)}, 'stats': self.stats.clone(),
                           'done': terminal[:, None], 'terminated': (success | failure)[:, None], 'truncated': timeout[:, None]},
                          self.batch_size, device=self.device)
