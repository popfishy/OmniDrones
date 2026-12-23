"""Empty-room suspension, open-strand contact and transport of a 40 g test sphere."""

import math

import numpy as np
import omni.usd
import torch
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

from omni_drones.views import RigidPrimView

from .net_gate import NetGate
from .differential_airframe import calibrate_airframe, disable_rotor_joint_drives
from .suspended_ball_physics import sphere_contact, suspension_force
from .suspended_ball_trajectory import SuspendedBallTrajectory


class NetSuspendedBall(NetGate):
    _observation_size = 51
    reference_failures = ('', 'ceiling', 'field_boundary', 'floor', 'invalid_suspension', 'reversed_approach')
    reward_terms = ('position', 'horizontal_velocity', 'vertical_velocity', 'tether', 'contact',
                    'support', 'relative_velocity', 'transport', 'recovery', 'complete', 'legacy')
    _extra_stats = (
        'contact_step', 'break_step', 'support_step', 'peak_tension_n', 'peak_contact_n',
        'max_relative_support_s', 'transport_m', 'recovery_step', 'effective_contact_vx_m_s',
        'effective_contact_vz_m_s', 'peak_attachment_m', 'minimum_spacing_m',
        'minimum_ceiling_clearance_m', 'position_rmse_m', 'velocity_rmse_m_s',
        'break_due_to_contact', 'last_contact_before_break_step', 'complete_success',
        'speed_pass', 'high_speed_complete', 'contact_speed_m_s', 'residual_saturation_fraction',
    ) + tuple(f'reward_{term}' for term in reward_terms)

    def __init__(self, cfg, headless):
        self.airframe = cfg.task.get('suspended_differential')
        if self.airframe:
            self.drone_envelope_radius_m = self.airframe.envelope_radius_m
        self.reference = SuspendedBallTrajectory(cfg.task)
        self.ball_cfg = cfg.task.ball
        self.assessment = cfg.task.assessment
        generalization = cfg.task.get('generalization')
        self.generalization = generalization if generalization and generalization.enabled else None
        self.speed_reward = cfg.task.get('high_speed_reward')
        self.high_speed_threshold = float(self.speed_reward.contact_threshold_m_s) if self.speed_reward else 4.5
        if self.speed_reward and self.speed_reward.enabled:
            if not 0 < self.high_speed_threshold < self.speed_reward.contact_full_reward_m_s:
                raise ValueError('Speed shaping requires an increasing pair of positive speeds')
        if cfg.sim.substeps != 1:
            raise ValueError('NetSuspendedBall requires one physics substep per control step')
        super().__init__(cfg, headless)
        if self.airframe:
            calibrate_airframe(self)
            self.controller.pos_gain.mul_(self.controller.pos_gain.new_tensor(self.airframe.position_gain_scale))
        self.cargo_mass = 0.0  # The test sphere is always a separate rigid body.
        self.ball = RigidPrimView('/World/envs/env_.*/Suspension/Ball', reset_xform_properties=False)
        self.ball.initialize()
        _, self.ball_rotation = self.ball.get_world_poses(clone=True)
        self.ball_initial = self.envs_positions + self.envs_positions.new_tensor(self.ball_cfg.position_m)
        self.anchor = self.envs_positions + self.ball_initial.new_tensor([
            *self.ball_cfg.position_m[:2], cfg.task.ceiling_m,
        ])
        self.gravity = abs(float(cfg.sim.gravity[2]))
        self.attribution_steps = max(1, round((2 / 62) / self.dt)) if self.airframe else 2
        self.rest_length = (cfg.task.ceiling_m - self.ball_cfg.position_m[2]
                            - self.ball_cfg.mass_kg * self.gravity / self.ball_cfg.cable_stiffness_n_m)
        if self.rest_length <= 0:
            raise ValueError('The sphere must hang below its fixed anchor')
        self.field_half = self.formation.new_tensor(cfg.task.field_size) / 2
        self.ceiling = float(cfg.task.ceiling_m)
        self.reference_final_step = math.ceil(self.reference.times[-1] / self.dt)
        if self.reference_final_step >= self.max_episode_length:
            raise ValueError('The trajectory must finish before the episode time limit')
        times = np.arange(self.max_episode_length + 2) * self.dt
        self.reference_table = self.formation.new_tensor(self.reference.sample(times))
        self.formation_table = self.formation.new_tensor(self.reference.formation(times, self.formation[0].cpu().numpy()))
        self.attitude_table = self.formation.new_tensor(self.reference.attitude(times))
        self.nominal_drone_offset = self.hover_position[..., 2].mean(1) - self.reference_table[0, 0, 2]
        if self.airframe and self.airframe.altitude_ramp_s > 0:
            duration = self.airframe.altitude_ramp_s
            nodes, _, _, _ = self._link_poses()
            delta = nodes[0, :, 2].mean() - self.reference_table[0, 0, 2]
            u = self.formation.new_tensor(times / duration).clamp_max(1.)
            self.reference_table[:, 0, 2] += delta * (1-u**3*(10-15*u+6*u**2))
            self.reference_table[:, 1, 2] -= delta * 30*u**2*(1-u)**2 / duration
            self.reference_table[:, 2, 2] -= delta * 60*u*(1-u)*(1-2*u) / duration**2
        nominal_top = (self.reference_table[:, 0, 2, None] + self.formation_table[:, 0, :, 2]).max()
        self.nominal_ceiling_clearance = self.ceiling - float(nominal_top + self.nominal_drone_offset.max() + self.drone_envelope_radius_m)
        if self.nominal_ceiling_clearance <= 0:
            raise ValueError('The nominal aircraft envelope intersects the ceiling')
        points = self.formation_table[:, 0]
        self.nominal_spacing = float((points[:, (0, 0, 0, 1, 1, 2)] - points[:, (1, 2, 3, 2, 3, 3)]).norm(dim=-1).min())
        if self.nominal_spacing < self.assessment.min_spacing_m:
            raise ValueError('The nominal aircraft spacing is below the acceptance limit')
        ref_cfg = cfg.task.trajectory
        self.position_gain = self.formation.new_tensor(ref_cfg.center_position_gain)
        self.velocity_gain = self.formation.new_tensor(ref_cfg.center_velocity_gain)
        self.correction_limit = self.formation.new_tensor(ref_cfg.center_max_correction_m)
        self.residual_scale = self.formation.new_tensor(ref_cfg.residual_position_m)
        self.residual_alpha = -math.expm1(-self.dt / ref_cfg.residual_filter_s)
        self.residual_offset = torch.zeros_like(self.formation)
        self.feedforward = torch.zeros_like(self.formation)
        self.ball_position = self.ball_initial - self.envs_positions
        self.ball_velocity = torch.zeros_like(self.ball_position)
        self.contact_force = torch.zeros_like(self.ball_position)
        self.suspension_n = self.formation.new_zeros(self.num_envs)
        self.applied_tension_n = self.suspension_n.clone()
        self.penetration_m = self.suspension_n.clone()
        self.broken = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.break_due_to_contact = self.broken.clone()
        self.first_contact_step = torch.zeros_like(self.broken, dtype=torch.long)
        self.last_contact_step = self.first_contact_step.clone()
        self.last_contact_before_break_step = self.first_contact_step.clone()
        self.break_step = self.first_contact_step.clone()
        self.support_step = self.first_contact_step.clone()
        self.recovery_step = self.first_contact_step.clone()
        self.hold_steps = self.first_contact_step.clone()
        self.longest_support = self.first_contact_step.clone()
        self.recovery_hold = self.first_contact_step.clone()
        self.break_x = self.suspension_n.clone()
        self.break_ball_x = self.suspension_n.clone()
        self.contact_velocity = torch.zeros_like(self.ball_position)
        self.peak_tension = self.suspension_n.clone()
        self.peak_contact = self.suspension_n.clone()
        self.peak_attachment = self.suspension_n.clone()
        self.minimum_spacing = self.suspension_n.new_full(self.suspension_n.shape, float('inf'))
        self.minimum_ceiling = self.minimum_spacing.clone()
        self.error_squares = self.formation.new_zeros((self.num_envs, 2))
        self.error_samples = self.first_contact_step.clone()
        self.applying_reset_forces = False
        self.contact_snapshot = self.formation.new_zeros((self.num_envs, 10))
        self.break_snapshot = torch.zeros_like(self.contact_snapshot)
        self.local_contact_tilt = self.suspension_n.clone()
        self.peak_penetration = self.suspension_n.clone()
        self.first_limit_step = self.first_contact_step.clone()
        self.first_limit_code = self.first_contact_step.clone()
        self.saturation_steps = self.first_contact_step.clone()
        self.peak_throttle = self.suspension_n.clone()
        self.first_slack_step = self.first_contact_step.clone()
        self.first_reload_step = self.first_contact_step.clone()
        self.last_support_step = self.first_contact_step.clone()
        self.reward_components = self.formation.new_zeros((self.num_envs, len(self.reward_terms)))
        self.reward_totals = torch.zeros_like(self.reward_components)
        self.rewarded_support = self.suspension_n.clone()
        self.rewarded_transport = self.suspension_n.clone()
        self.residual_saturated_steps = self.first_contact_step.clone()
        if self.generalization:
            self._initialize_generalization(times)

    def _initialize_generalization(self, times):
        cfg = self.generalization
        self.scenario_bounds = self.formation.new_tensor([
            cfg.ball_height_m, cfg.start_x_m, cfg.start_y_m, cfg.start_z_offset_m,
        ])
        self.scenario = self.scenario_bounds.mean(-1).expand(self.num_envs, -1).clone()
        self.fixed_scenarios = None
        self.reference_batch = self.reference_table.expand(self.num_envs, -1, -1, -1).clone()
        self.reference_valid = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.reference_failure_code = torch.zeros_like(self.first_contact_step)
        self.position_noise = torch.zeros_like(self.ball_position)
        self.position_noise_rng = torch.Generator(device=self.device)
        self.rest_length = self.suspension_n.new_full((self.num_envs,), self.rest_length)
        self.environment_ids = torch.arange(self.num_envs, device=self.device)

        def blend(start, finish):
            duration = finish - start
            u = np.clip((times - start) / duration, 0., 1.)
            return np.stack((u**3 * (10 - 15*u + 6*u**2),
                             30*u**2 * (1-u)**2 / duration,
                             60*u * (1-u) * (1-2*u) / duration**2), axis=-1)

        mid = self.reference.mid
        lateral = -blend(1.5, mid - 1.0)
        lateral[:, 0] += 1.
        # Pull the entrance onto the new start and converge before the catch.
        # Start the longitudinal transition after the original takeoff plateau.
        longitudinal = -blend(2., mid - .55)
        longitudinal[:, 0] += 1.
        height = blend(2., mid - 1.0) - blend(mid + 1.0, self.reference.times[-1])
        self.scenario_blends = self.formation.new_tensor(np.stack((longitudinal, lateral, height), axis=-1))

    def _reset_scenarios(self, env_ids):
        cfg = self.generalization
        if self.fixed_scenarios is None:
            unit = torch.rand((len(env_ids), 4), device=self.device)
            scenario = self.scenario_bounds.mean(-1) + (unit - .5) * self.scenario_bounds.diff().squeeze(-1) * cfg.range_scale
        else:
            scenario = self.fixed_scenarios[env_ids]
        self.scenario[env_ids] = scenario
        height, x, y, z = scenario.unbind(1)
        self.ball_initial[env_ids, 2] = self.envs_positions[env_ids, 2] + height
        self.rest_length[env_ids] = self.ceiling - height - self.ball_cfg.mass_kg * self.gravity / self.ball_cfg.cable_stiffness_n_m
        noise = self._sample_position_noise(len(env_ids))
        self.position_noise[env_ids] = noise
        offset = torch.column_stack((x - self.cfg.task.start_x, y, height + cfg.ball_height_bias_m - self.ball_cfg.position_m[2]))
        offset[:, :2] += noise[:, :2]
        reference = self.reference_table[None] + self.scenario_blends[None] * offset[:, None, None, :]
        start_height = self.scenario_blends[:, :, 1]
        reference[..., 2] += (z + noise[:, 2])[:, None, None] * start_height
        top = (reference[:, :, 0, 2] + self.formation_table[:, 0, :, 2].amax(-1)).amax(1)
        clearance = self.ceiling - top - self.nominal_drone_offset[env_ids] - self.drone_envelope_radius_m
        xy = reference[:, :, 0, :2].abs() + self.formation_table[:, 0, :, :2].abs().amax(1)
        side_clearance = self.field_half - xy.amax(1) - self.drone_envelope_radius_m
        limits = torch.column_stack((clearance <= 0, (side_clearance <= 0).any(1),
                                     reference[:, :, 0, 2].amin(1) < 1.,
                                     (self.rest_length[env_ids] <= 0) | (height <= self.ball_cfg.radius_m),
                                     reference[:, :, 1, 0].amin(1) < -1e-5))
        self.reference_valid[env_ids] = ~limits.any(1)
        self.reference_failure_code[env_ids] = (limits.long().argmax(1) + 1) * limits.any(1)
        self.reference_batch[env_ids] = torch.where(self.reference_valid[env_ids, None, None, None],
                                                    reference, self.reference_table)

    def _sample_starts(self, env_ids):
        if self.generalization:
            return self.scenario[env_ids, 1:3]
        return super()._sample_starts(env_ids)

    def _set_seed(self, seed=-1):
        super()._set_seed(seed)
        if hasattr(self, 'position_noise_rng'):
            self.position_noise_rng.manual_seed(seed)

    def _sample_position_noise(self, count):
        sigma = self.generalization.net_position_noise_m
        if not sigma:
            # Preserve the reset sampling sequence of the nominal training runs.
            return torch.randn((count, 3), device=self.device) * 0.
        return torch.randn((count, 3), generator=self.position_noise_rng, device=self.device) * sigma

    def _reset_offset(self, env_ids, starts):
        if self.generalization:
            return self.scenario[env_ids, 1:]
        return super()._reset_offset(env_ids, starts)

    def _reference_at(self, step):
        if self.generalization:
            return self.reference_batch[self.environment_ids, step]
        return self.reference_table[step]

    def _post_clone(self):
        super()._post_clone()
        if self.airframe:
            disable_rotor_joint_drives(self)

    def _design_scene(self):
        self._spawn_assembly()
        stage = omni.usd.get_context().get_stage()
        length, width = self.cfg.task.field_size
        ceiling = self.cfg.task.ceiling_m
        room = self.template_env_ns + '/Room'
        for name, center in (('Floor', -0.05), ('Ceiling', ceiling + 0.05)):
            slab = UsdGeom.Cube.Define(stage, f'{room}/{name}')
            slab.CreateSizeAttr(1.0)
            slab.AddTranslateOp().Set((0.0, 0.0, center))
            slab.AddScaleOp().Set((length, width, 0.1))
            slab.CreateDisplayColorAttr([(0.40, 0.48, 0.54)])
            UsdPhysics.CollisionAPI.Apply(slab.GetPrim())
            if name == 'Ceiling':
                slab.CreateDisplayOpacityAttr([0.18])
        station = self.template_env_ns + '/Suspension'
        ball = UsdGeom.Sphere.Define(stage, station + '/Ball')
        ball.AddTranslateOp().Set(tuple(self.ball_cfg.position_m))
        ball.CreateRadiusAttr(self.ball_cfg.radius_m)
        ball.CreateDisplayColorAttr([(1., .55, .12)])
        UsdPhysics.RigidBodyAPI.Apply(ball.GetPrim())
        UsdPhysics.MassAPI.Apply(ball.GetPrim()).CreateMassAttr(self.ball_cfg.mass_kg)
        PhysxSchema.PhysxRigidBodyAPI.Apply(ball.GetPrim()).CreateSleepThresholdAttr(0.0)
        pin = UsdGeom.Sphere.Define(stage, station + '/Anchor')
        pin.AddTranslateOp().Set((*self.ball_cfg.position_m[:2], ceiling - 0.02))
        pin.CreateRadiusAttr(0.08)
        pin.CreateDisplayColorAttr([(0.9, 0.7, 0.3)])

    def _reset_idx(self, env_ids):
        if self.generalization:
            self._reset_scenarios(env_ids)
        self.ball.set_world_poses(self.ball_initial[env_ids], self.ball_rotation[env_ids], env_ids)
        self.ball.set_velocities(torch.zeros_like(self.ball.get_velocities()[env_ids]), env_ids)
        for value in (
            self.contact_force, self.suspension_n, self.applied_tension_n, self.penetration_m, self.broken,
            self.break_due_to_contact, self.first_contact_step, self.last_contact_step,
            self.last_contact_before_break_step, self.break_step, self.support_step,
            self.recovery_step, self.hold_steps, self.longest_support, self.recovery_hold, self.break_x, self.break_ball_x,
            self.contact_velocity, self.peak_tension, self.peak_contact, self.peak_attachment,
            self.error_squares, self.error_samples, self.residual_offset, self.feedforward,
            self.contact_snapshot, self.break_snapshot, self.local_contact_tilt, self.peak_penetration,
            self.first_limit_step, self.first_limit_code, self.saturation_steps, self.peak_throttle,
            self.first_slack_step, self.first_reload_step, self.last_support_step,
            self.reward_components, self.reward_totals, self.rewarded_support, self.rewarded_transport,
            self.residual_saturated_steps,
        ):
            value[env_ids] = 0
        self.minimum_spacing[env_ids] = float('inf')
        self.minimum_ceiling[env_ids] = float('inf')
        self.applying_reset_forces = True
        try:
            super()._reset_idx(env_ids)
        finally:
            self.applying_reset_forces = False

    def _target_acceleration(self):
        return self.load_acceleration + self.feedforward

    def _pre_sim_step(self, tensordict):
        step = (self.progress_buf.long() + 1).clamp_max(len(self.reference_table) - 1)
        p, v, a = self._reference_at(step).unbind(1)
        dp, dv, da = self.formation_table[step].unbind(1)
        self.last_action = tensordict['agents', 'action'].nan_to_num().clamp(-1, 1)
        residual = self.last_action * self.residual_scale
        mean = residual.mean(1, keepdim=True)
        adjustment = self.residual_alpha * (mean + 0.30 * (residual - mean) - self.residual_offset)
        self.residual_offset += adjustment
        estimate = self.net_center + self.position_noise if self.generalization else self.net_center
        correction = self.position_gain * (p - estimate) + self.velocity_gain * (v - self.net_velocity)
        center = p + correction.clamp(-self.correction_limit, self.correction_limit)
        center[:, 2] += self.nominal_drone_offset
        self.command_position[:] = center[:, None] + dp + self.residual_offset
        self.command_velocity[:] = v[:, None] + dv + adjustment / self.dt
        self.feedforward[:] = a[:, None] + da
        self._apply_control()

    def _apply_payload_forces(self):
        cfg = self.ball_cfg
        ball, _ = self.ball.get_world_poses(clone=False)
        velocity, omega = self.ball.get_velocities(clone=False).split(3, dim=-1)
        if self.applying_reset_forces and not getattr(self, 'settling_live_state', False):
            mask = self.reset_pending[:, None]
            ball = torch.where(mask, self.ball_initial, ball)
            velocity = torch.where(mask, 0., velocity)
            omega = torch.where(mask, 0., omega)
        nodes, _ = self.group.net_nodes_view.get_world_poses(clone=False)
        node_velocity = self.group.net_nodes_view.get_velocities(clone=False)[..., :3]
        direction, tension = suspension_force(ball, velocity, self.anchor, self.rest_length,
                                              cfg.cable_stiffness_n_m, cfg.cable_damping_n_s_m)
        force, torque, reaction, penetration, local_tilt, self.normal_force = sphere_contact(
            ball, velocity, omega, nodes, node_velocity, self.net_edges, cfg.radius_m,
            cfg.contact_stiffness_n_m, cfg.contact_damping_n_s_m, cfg.friction,
            rope_radius=cfg.net_line_radius_m, diagnostics=getattr(self, 'contact_diagnostics', None),
        )
        valid = torch.isfinite(ball).all(1) & torch.isfinite(direction).all(1) & torch.isfinite(force).all(1)
        force = torch.where(valid[:, None], force, 0.)
        reaction = torch.where(valid[:, None, None], reaction, 0.)
        active = ~self.reset_pending & valid
        step = self.progress_buf.long() + 1
        magnitude = force.norm(dim=-1)
        contact = active & (magnitude >= self.assessment.contact_threshold_n)
        first_contact = contact & (self.first_contact_step == 0)
        first_break = active & ~self.broken & (tension > cfg.break_tension_n)
        if not self.applying_reset_forces:
            velocity_before = node_velocity.mean(1)
            snapshot = torch.column_stack((velocity_before, self.net_pitch, self.net_roll, self.net_tilt, self.fitted_tilt,
                                           local_tilt, tension, self.drone_z.amax(1)-self.drone_z.amin(1)))
            self.contact_snapshot = torch.where(first_contact[:, None], snapshot, self.contact_snapshot)
            self.break_snapshot = torch.where(first_break[:, None], snapshot, self.break_snapshot)
        self.local_contact_tilt = torch.where(contact, local_tilt, 0.)
        self.peak_penetration = torch.maximum(self.peak_penetration, penetration.nan_to_num())
        suspended = active & ~self.broken & (self.first_contact_step > 0)
        self.first_slack_step = torch.where(suspended & (tension <= 1e-6) & (self.first_slack_step == 0),
                                            step, self.first_slack_step)
        self.first_reload_step = torch.where(suspended & (tension > 1e-6) & (self.first_slack_step > 0)
                                             & (self.first_reload_step == 0), step, self.first_reload_step)
        self.first_contact_step = torch.where(first_contact, step, self.first_contact_step)
        self.contact_velocity = torch.where(first_contact[:, None], node_velocity.mean(1), self.contact_velocity)
        self.break_step = torch.where(first_break, step, self.break_step)
        self.break_x = torch.where(first_break, nodes[..., 0].mean(1) - self.envs_positions[:, 0], self.break_x)
        self.break_ball_x = torch.where(first_break, ball[:, 0] - self.envs_positions[:, 0], self.break_ball_x)
        # The rope breaks from physical tension. Provenance is scored separately.
        self.break_due_to_contact |= (first_break & (self.last_contact_step > 0)
                                      & (step - self.last_contact_step <= self.attribution_steps))
        self.last_contact_before_break_step = torch.where(
            first_break, self.last_contact_step, self.last_contact_before_break_step,
        )
        self.last_contact_step = torch.where(contact, step, self.last_contact_step)
        self.broken |= first_break
        self.suspension_n = torch.where(~self.broken | first_break, tension, 0.).nan_to_num()
        self.applied_tension_n = torch.where(~self.broken & valid, tension, 0.)
        self.contact_force = force
        self.penetration_m = penetration.nan_to_num()
        self.peak_tension = torch.maximum(self.peak_tension, self.suspension_n)
        self.peak_contact = torch.maximum(self.peak_contact, magnitude)
        self.ball.apply_forces_and_torques_at_pos(
            forces=(force + direction * self.applied_tension_n[:, None]).nan_to_num(),
            torques=torque.nan_to_num(), is_global=True,
        )
        self.group.apply_net_forces(external_node_forces=reaction)

    def _update_gate_progress(self):
        step = self.progress_buf.long().clamp_max(len(self.reference_table) - 1)
        self.reference_position, self.reference_velocity, self.reference_acceleration = self._reference_at(step).unbind(1)
        world_ball, _ = self.ball.get_world_poses(clone=False)
        self.ball_position = world_ball - self.envs_positions
        self.ball_velocity = self.ball.get_velocities(clone=False)[..., :3]
        self.net_velocity = self.group.net_nodes_view.get_velocities(clone=False)[..., :3].mean(1)
        nodes, _, _, _ = self._link_poses()
        corners = nodes[:, self.group.corner_indices]
        length = (corners[:, 1] + corners[:, 3] - corners[:, 0] - corners[:, 2]) / 2
        width = (corners[:, 0] + corners[:, 1] - corners[:, 2] - corners[:, 3]) / 2
        normal = torch.nn.functional.normalize(torch.linalg.cross(length, width), dim=-1)
        normal *= torch.where(normal[:, 2:] < 0, -1., 1.)
        self.net_pitch = torch.atan2(normal[:, 0], normal[:, 2]).rad2deg()
        self.net_roll = torch.atan2(-normal[:, 1], normal[:, 2]).rad2deg()
        self.net_tilt = torch.atan2(normal[:, :2].norm(dim=-1), normal[:, 2]).rad2deg()
        centered = nodes - nodes.mean(1, keepdim=True)
        xy, z = centered[..., :2], centered[..., 2]
        xx, yy = xy.square().sum(1).unbind(1)
        x, y = xy.unbind(-1)
        xy_sum = (x*y).sum(1)
        xz, yz = (xy*z[..., None]).sum(1).unbind(1)
        determinant = (xx*yy-xy_sum.square()).clamp_min(1e-9)
        slope = torch.hypot(yy*xz-xy_sum*yz, xx*yz-xy_sum*xz)/determinant
        self.fitted_tilt = slope.atan().rad2deg()
        self.net_sag = ((corners.mean(1) - self.net_center) * normal).sum(-1)
        self.relative_position = self.ball_position - self.net_center
        self.relative_speed = (self.ball_velocity - self.net_velocity).norm(dim=-1)
        self.ceiling_clearance = self.ceiling - self.current_max[:, :, 2].amax(1)
        drones = (self.current_min[:, :4] + self.current_max[:, :4]) / 2
        self.drone_z = drones[..., 2]
        self.spacing = (drones[:, (0, 0, 0, 1, 1, 2)] - drones[:, (1, 2, 3, 2, 3, 3)]).norm(dim=-1).amin(1)
        horizontal_offset = self.ball_position[:, None, :2] - corners[..., :2]
        # The authored corner order is top left, top right, bottom left, bottom right.
        order = [0, 1, 3, 2]
        edges = corners[:, order, :2].roll(-1, dims=1) - corners[:, order, :2]
        offsets = horizontal_offset[:, order]
        cross = edges[..., 0] * offsets[..., 1] - edges[..., 1] * offsets[..., 0]
        self.contained = (cross <= 0).all(1) | (cross >= 0).all(1)
        self.corner_positions = corners
        self.edge_cross = cross
        self.edge_vectors = edges

    def _shared_observation(self):
        center = self.net_center
        relative = self.relative_position
        if self.generalization:
            cfg = self.generalization
            if cfg.net_position_noise_m:
                self.position_noise = self._sample_position_noise(self.num_envs)
            center = center + self.position_noise
            relative = relative - self.position_noise
            relative[:, 2] += cfg.ball_height_bias_m
        base = torch.cat((center / 4, self.start_xy / 4), dim=-1) if self.generalization else super()._shared_observation()
        return torch.cat((base, self.reference_position - center,
                          self.reference_velocity - self.net_velocity, self.reference_acceleration,
                          relative, self.relative_speed[:, None], self.broken[:, None].float()), dim=-1)

    def _out_of_bounds(self):
        outside = ((self.current_min[..., 2].amin(1) < 0.12) | (self.ceiling_clearance < 0.0)
                | (self.current_min[..., :2].amin(1) < -self.field_half).any(1)
                | (self.current_max[..., :2].amax(1) > self.field_half).any(1)
                | (self.broken & (self.ball_position[:, 2] <= self.ball_cfg.radius_m)))
        return outside | ~self.reference_valid if self.generalization else outside

    def _mission_complete(self):
        velocity = self.contact_velocity
        approach = ((velocity[:, 0] >= self.assessment.min_approach_vx_m_s)
                    & (velocity[:, 2] >= self.cfg.task.trajectory.mid_vz_m_s * self.assessment.min_approach_vz_fraction))
        return ((self.progress_buf >= self.reference_final_step) & (self.recovery_step > 0)
                & self.currently_recovered & self.supporting & self.break_due_to_contact & approach
                & (self.peak_attachment <= self.assessment.max_attachment_m)
                & (self.minimum_spacing >= self.assessment.min_spacing_m))

    def _staged_reward(self, step, speed, speed_pass, success, transport):
        cfg = self.speed_reward
        time = step * self.dt
        approach = (1 - (self.reference.mid - time).abs() / cfg.approach_window_s).clamp(0, 1)
        approach *= self.first_contact_step == 0
        position = (self.net_center - self.reference_position).norm(dim=-1)
        velocity = self.net_velocity - self.reference_velocity
        safety_start = 0.75 * self.assessment.max_attachment_m
        tether = ((self.attachment_error - safety_start) / safety_start).clamp(0, 1)
        quality = ((speed - (self.high_speed_threshold - 0.15)) /
                   (cfg.contact_full_reward_m_s - (self.high_speed_threshold - 0.15))).clamp(0, 1)
        first_contact = self.first_contact_step == step
        confirmed_support = self.break_due_to_contact & self.supporting
        support_time = (self.hold_steps * self.dt).clamp_max(cfg.support_credit_s) * confirmed_support
        support_credit = (support_time - self.rewarded_support).clamp_min(0.)
        self.rewarded_support = torch.maximum(self.rewarded_support, support_time)
        progress = torch.where(confirmed_support, transport.clamp(0, self.assessment.transport_distance_m), 0.)
        new_progress = (progress - self.rewarded_transport).clamp_min(0.)
        self.rewarded_transport = torch.maximum(self.rewarded_transport, progress)
        terminal_success = success if self.generalization else success & speed_pass
        return torch.column_stack((
            -self.dt * cfg.position_weight * approach * (position / .25).clamp_max(2.).square(),
            -self.dt * cfg.horizontal_velocity_weight * approach * (velocity[:, :2].norm(dim=-1) / .5).clamp_max(2.).square(),
            -self.dt * cfg.vertical_velocity_weight * approach * (velocity[:, 2].abs() / .4).clamp_max(2.).square(),
            -self.dt * cfg.tether_weight * (time >= 2.) * tether.square(),
            torch.zeros_like(speed) if self.generalization else cfg.contact_weight * first_contact * quality,
            cfg.support_weight * support_credit,
            -self.dt * cfg.relative_velocity_weight * confirmed_support * (time <= self.reference.times[-1]) *
            self.relative_speed.clamp_max(2.).square(),
            cfg.transport_weight * new_progress / self.assessment.transport_distance_m,
            cfg.recovery_weight * self.break_due_to_contact * (self.recovery_step == step),
            cfg.complete_weight * terminal_success - 12.0 * success,
            torch.zeros_like(speed),
        )).nan_to_num()

    def _task_reward(self, result, step, contact_speed, speed_pass, success, transport, errors):
        if self.speed_reward and self.speed_reward.enabled:
            return self._staged_reward(step, contact_speed, speed_pass, success, transport)
        self.reward_components[:, -1] = -0.08 * errors[:, 0].nan_to_num().clamp_max(4).square() + 0.2 * self.supporting
        return self.reward_components

    def _compute_reward_and_done(self):
        cfg = self.assessment
        step = self.progress_buf.long()
        self.supporting = self.broken & self.contained & (self.contact_force[:, 2] >= cfg.support_threshold_n)
        self.last_support_step = torch.where(self.supporting, step, self.last_support_step)
        self.hold_steps = torch.where(self.supporting, self.hold_steps + 1, 0)
        self.longest_support = torch.maximum(self.longest_support, self.hold_steps)
        supported = self.hold_steps >= math.ceil(cfg.support_seconds / self.dt)
        self.support_step = torch.where(supported & (self.support_step == 0), step, self.support_step)
        transport = torch.minimum(self.ball_position[:, 0] - self.break_ball_x, self.net_center[:, 0] - self.break_x)
        transport = torch.where(self.broken, transport, 0.)
        stable = (supported & (transport >= cfg.transport_distance_m) & (self.net_tilt <= cfg.recovery_tilt_deg)
                  & (self.net_velocity.norm(dim=-1) <= cfg.recovery_net_speed_m_s)
                  & (self.relative_speed <= cfg.recovery_relative_speed_m_s))
        terminal_error = (self.net_center - self._reference_at(-1)[..., 0, :]).norm(dim=-1)
        self.recovery_hold = torch.where(stable & (terminal_error <= cfg.terminal_position_error_m), self.recovery_hold + 1, 0)
        self.currently_recovered = self.recovery_hold >= math.ceil(cfg.recovery_seconds / self.dt)
        self.recovery_step = torch.where(self.currently_recovered & (self.recovery_step == 0), step, self.recovery_step)
        self.peak_attachment = torch.maximum(self.peak_attachment, self.attachment_error * (step * self.dt >= 2.))
        self.minimum_spacing = torch.minimum(self.minimum_spacing, self.spacing)
        self.minimum_ceiling = torch.minimum(self.minimum_ceiling, self.ceiling_clearance)
        throttle = self.drone.throttle.amax(dim=(1, 2))
        self.peak_throttle = torch.maximum(self.peak_throttle, throttle)
        self.saturation_steps += (throttle >= .995).long()
        limits = torch.stack((self.ceiling_clearance < 0, self.spacing < cfg.min_spacing_m,
                              (step*self.dt >= 2.) & (self.attachment_error > cfg.max_attachment_m),
                              ~self.finite, self.broken & (self.ball_position[:, 2] <= self.ball_cfg.radius_m)), dim=1)
        first = (self.first_limit_step == 0) & limits.any(1)
        self.first_limit_step = torch.where(first, step, self.first_limit_step)
        self.first_limit_code = torch.where(first, limits.long().argmax(1)+1, self.first_limit_code)
        errors = torch.column_stack(((self.net_center - self.reference_position).norm(dim=-1),
                                     (self.net_velocity - self.reference_velocity).norm(dim=-1)))
        self.error_squares += errors.square().nan_to_num()
        self.error_samples += 1
        rms = (self.error_squares / self.error_samples[:, None]).sqrt()
        result = super()._compute_reward_and_done()
        stats = result['stats']
        success = stats['stage_success'][:, 0].bool()
        contact_speed = self.contact_velocity.norm(dim=-1)
        speed_pass = (self.first_contact_step > 0) & (contact_speed > self.high_speed_threshold)
        self.residual_saturated_steps += (self.last_action.abs().amax(dim=(1, 2)) >= .98).long()
        self.reward_components = self._task_reward(result, step, contact_speed, speed_pass, success, transport, errors)
        self.reward_totals += self.reward_components
        values = (self.first_contact_step, self.break_step, self.support_step, self.peak_tension, self.peak_contact,
                  self.longest_support * self.dt, transport, self.recovery_step, self.contact_velocity[:, 0],
                  self.contact_velocity[:, 2], self.peak_attachment, self.minimum_spacing, self.minimum_ceiling,
                  rms[:, 0], rms[:, 1], self.break_due_to_contact, self.last_contact_before_break_step,
                  success, speed_pass, speed_pass & success, contact_speed,
                  self.residual_saturated_steps / step.clamp_min(1), *self.reward_totals.unbind(1))
        for key, value in zip(self._extra_stats, values):
            self.stats[key][:, 0] = value
            stats[key][:, 0] = value
        shaping = self.reward_components.sum(1, keepdim=True)
        self.stats['return'] += shaping
        stats['return'] += shaping
        result['agents', 'reward'] = result['agents', 'reward'] + shaping[:, None]
        return result
