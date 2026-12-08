"""Timed net-centre transport with an independent formation-width schedule."""

import math

import numpy as np
import torch

from omni_drones.utils.torch import quat_axis

from .gate_geometry import gate_sweep
from .net_gate_course import NetGateCourse
from .net_gate_loading import NetGateLoading
from .spatial_trajectory import build_trajectory
from .timed_trajectory import TimedTrajectory, formation_profile


class NetGateTrajectory(NetGateCourse):
    _observation_size = 51
    tracking_metrics = (
        "position_rmse_m", "position_peak_m", "velocity_rmse_m_s", "velocity_peak_m_s",
        "progress_min_m_s", "spacing_min_m", "attachment_max_m", "flight_attachment_max_m", "net_width_max_m",
        "assembly_width_max_m", "net_sag_max_m", "gate_1_clearance_m", "gate_2_clearance_m",
        "assessment_steps", "payload_retained", "first_failure_step", "first_failure_code",
        "complete_success",
    )
    _extra_stats = (*NetGateCourse._extra_stats, *tracking_metrics)
    metric_failures = (
        "position_peak", "minimum_progress", "spacing", "attachment", "gate_clearance",
        "position_rmse", "velocity_rmse", "assessment_coverage",
    )
    maneuver_metrics = (
        "actual_peak_speed_m_s", "actual_height_change_m", "actual_climb_m_s", "actual_descent_m_s",
        "actual_curvature_p95_m_inv", "lateral_peak_m", "left_spacing_min_m", "right_spacing_min_m",
        "actual_roll_min_deg", "actual_roll_max_deg", "actual_peak_tilt_deg", "bank_follow_fraction",
        "recovery_s", "peak_rotor_fraction", "maneuver_success",
    )

    def __init__(self, cfg, headless):
        self.trajectory_cfg = cfg.task.trajectory
        self.station = self.trajectory_cfg.legacy
        self.use_legacy = self.trajectory_cfg.guidance == "legacy"
        if self.trajectory_cfg.guidance not in ("timed", "legacy"):
            raise ValueError("Trajectory guidance must be timed or legacy")
        self.width_values = tuple(float(width) for width in cfg.task.gate_widths)
        if len(self.width_values) != 2 or min(self.width_values) <= 0 or cfg.sim.substeps != 1:
            raise ValueError("Timed transport needs two positive gate widths and one substep")
        self.generated = 'generated' in self.trajectory_cfg
        if self.generated:
            self._extra_stats = (*self._extra_stats, *self.maneuver_metrics)
            self.metric_failures = (*self.metric_failures, "velocity_peak", "maneuver_profile")
        super().__init__(cfg, headless)
        self.reference = (
            self._build_generated_reference(cfg.task) if self.generated else TimedTrajectory(
                self.trajectory_cfg.waypoints, self.trajectory_cfg.initial_velocity,
                self.trajectory_cfg.final_velocity,
            )
        )
        self.reference_final_step = math.ceil(self.reference.times[-1] / self.dt)
        if self.reference_final_step >= self.max_episode_length:
            raise ValueError("Trajectory must finish before the episode time limit")
        if self.generated:
            self.max_episode_length = min(self.max_episode_length, self.reference_final_step + math.ceil(3 / self.dt))
        times = np.arange(self.max_episode_length + 2) * self.dt
        self.reference_table = self.gates.new_tensor(self.reference.sample(times))
        self.reference_table[times > self.reference.times[-1], 2] = 0
        contract = self.reference.contract if self.generated else self.trajectory_cfg.shape_contract_s
        expand = self.reference.expand if self.generated else self.trajectory_cfg.shape_expand_s
        self.width_table = self.gates.new_tensor(formation_profile(
            times, contract, expand, self.trajectory_cfg.compressed_scale,
        ))
        if self.generated:
            pairs = self.formation[0].cpu().numpy()
            self.reference_gate_clearance = self.reference.check_gate_clearance(
                pairs, self.trajectory_cfg.compressed_scale, cfg.task.gate_widths, self.post_radius,
                self.post_height, float(self.hover_position[0, :, 2].mean() - self.reference_table[0, 0, 2]),
            )
            self.formation_table = self.gates.new_tensor(self.reference.formation(
                times, pairs, self.trajectory_cfg.compressed_scale,
            ))
            self.attitude_table = self.gates.new_tensor(self.reference.attitude(times))
        self.widths = self.gates.new_tensor(self.width_values)
        self.posts = self.gates.new_tensor([self._post_offsets(i) for i in range(2)])[None, :, None]
        self.nominal_drone_height_offset = self.hover_position[..., 2].mean(1)
        self.nominal_drone_height_offset -= self.reference_table[0, 0, 2]
        self.feedforward = torch.zeros_like(self.formation)
        self.position_gain = self.gates.new_tensor(self.trajectory_cfg.center_position_gain)
        self.velocity_gain = self.gates.new_tensor(self.trajectory_cfg.center_velocity_gain)
        self.correction_limit = self.gates.new_tensor(self.trajectory_cfg.center_max_correction_m)
        yaw = self.trajectory_cfg.yaw_rad
        self.yaw.fill_(yaw)
        self.heading = self.gates.new_tensor([math.cos(yaw), math.sin(yaw), 0])
        self.cross_heading = self.gates.new_tensor([-math.sin(yaw), math.cos(yaw), 0])
        self.residual_scale = self.gates.new_tensor(self.trajectory_cfg.residual_position_m)
        self.residual_offset = torch.zeros_like(self.formation)
        self.residual_alpha = -math.expm1(-self.dt / self.trajectory_cfg.residual_filter_s)
        self.measurement_alpha = -math.expm1(-self.dt / self.trajectory_cfg.measurement_filter_s)
        self.net_velocity = torch.zeros_like(self.envs_positions)
        self.filtered_velocity = self.net_velocity.clone()
        self.net_acceleration = self.net_velocity.clone()
        self.clearance = self.gates.new_full((self.num_envs, 2), float("inf"))
        self.minimum_spacing = self.gates.new_zeros(self.num_envs)
        self.samples = self.next_gate.clone()
        self.first_failure_step = self.samples.clone()
        self.first_failure_code = self.samples.clone()
        self.error_sums = self.gates.new_zeros(self.num_envs, 2)
        self.error_peaks = self.error_sums.clone()
        self.assembly_peaks = self.gates.new_zeros(self.num_envs, 5)
        self.assembly_minima = self.gates.new_full((self.num_envs, 2), float("inf"))
        self.assessment_start = self.trajectory_cfg.assessment.start_s
        self.assessment_end = self.trajectory_cfg.assessment.end_s
        if self.generated:
            speed = self.reference_table[:, 1].norm(dim=1)
            moving = speed >= 1.6 * self.trajectory_cfg.assessment.minimum_progress_m_s
            self.assessment_start = max(self.assessment_start, float(moving.long().argmax()) * self.dt)
            self.assessment_end = float(self.reference.time_at_distance(self.reference.path.length - 2.0))
            self.maneuver_max = self.gates.new_full((self.num_envs, 9), -float('inf'))
            self.bank_counts = self.gates.new_zeros(self.num_envs, 2)
            self.curvature_histogram = self.gates.new_zeros(self.num_envs, 101)
            self.recovery_hold = self.next_gate.clone()
            self.recovery_step = self.next_gate.clone()
            self.rotor_peak = self.gates.new_zeros(self.num_envs)
            self.actual_peak_speed = torch.zeros_like(self.rotor_peak)
            self.maneuver_lateral_peak = torch.zeros_like(self.rotor_peak)
            self.reference_metrics = self.reference.diagnostics()
            self.wide_entry_s = self.reference.time_at_distance(
                self.reference.gate_distances[1] - self.trajectory_cfg.generated.gate_buffer_m
            ).item()

    def _build_generated_reference(self, task):
        return build_trajectory(task)

    def _post_offsets(self, index):
        half = self.width_values[index] / 2 + self.post_radius
        return -half, half

    def _reset_idx(self, env_ids):
        for value in (
            self.feedforward, self.residual_offset, self.samples, self.error_sums,
            self.error_peaks, self.assembly_peaks, self.first_failure_step, self.first_failure_code,
        ):
            value[env_ids] = 0
        self.assembly_minima[env_ids] = float("inf")
        self.clearance[env_ids] = float("inf")
        if self.generated:
            self.yaw[env_ids] = self.attitude_table[0, 2]
            self.maneuver_max[env_ids] = -float('inf')
            for metric in (self.bank_counts, self.curvature_histogram, self.recovery_hold,
                           self.recovery_step, self.rotor_peak, self.actual_peak_speed,
                           self.maneuver_lateral_peak):
                metric[env_ids] = 0
        super()._reset_idx(env_ids)

    def _target_acceleration(self):
        return self.load_acceleration + self.feedforward

    def _reference_velocity(self):
        return NetGateLoading._reference_velocity(self)

    def _formation_offsets(self):
        return NetGateLoading._formation_offsets(self)

    def _pre_sim_step(self, tensordict):
        if self.use_legacy:
            super()._pre_sim_step(tensordict)
            return
        self.last_action = tensordict["agents", "action"].nan_to_num(nan=0.0).clamp(-1, 1)
        step = (self.progress_buf.long() + 1).clamp(max=len(self.reference_table) - 1)
        position, velocity, acceleration = self.reference_table[step].unbind(1)
        desired_offset = self.last_action * self.residual_scale
        common = desired_offset.mean(1, keepdim=True)
        desired_offset = common + 0.30 * (desired_offset - common)
        change = self.residual_alpha * (desired_offset - self.residual_offset)
        self.residual_offset += change
        if self.generated:
            offset, offset_velocity, offset_acceleration = self.formation_table[step].unbind(1)
            self.yaw[:] = self.attitude_table[step, 2, None, None]
        else:
            scale, scale_rate, scale_acc = self.width_table[step].unbind(1)
            forward = self.formation[..., :1] * self.heading
            lateral = self.formation[..., 1:2] * self.cross_heading
            offset = forward + lateral * scale[:, None, None]
            offset_velocity = lateral * scale_rate[:, None, None]
            offset_acceleration = lateral * scale_acc[:, None, None]
        correction = self.position_gain * (position - self.net_center)
        correction += self.velocity_gain * (velocity - self.filtered_velocity)
        correction = correction.clamp(-self.correction_limit, self.correction_limit)
        center = position + correction
        center[:, 2] += self.nominal_drone_height_offset
        self.command_position[:] = (
            center[:, None] + offset + self.residual_offset
        )
        self.command_velocity[:] = (
            velocity[:, None] + offset_velocity + change / self.dt
        )
        self.feedforward[:] = acceleration[:, None] + offset_acceleration
        self._apply_control()

    def _sweep_gates(self):
        return gate_sweep(
            self.previous_min[:, None] - self.gate_offsets,
            self.previous_max[:, None] - self.gate_offsets,
            self.current_min[:, None] - self.gate_offsets,
            self.current_max[:, None] - self.gate_offsets,
            self.posts, self.post_radius, self.post_height,
        )

    def _update_gate_progress(self):
        step = self.progress_buf.long().clamp(max=len(self.reference_table) - 1)
        self.reference_position, self.reference_velocity, self.reference_acceleration = (
            self.reference_table[step].unbind(1)
        )
        nodes, quats = self.group.net_nodes_view.get_world_poses(clone=False)
        velocities = self.group.net_nodes_view.get_velocities(clone=False)
        self.net_velocity = velocities[..., :3].mean(1)
        if self.cargo_mass:
            # Convert the loaded node's COM velocity to its geometric origin.
            com = self.cargo_mass * self.cargo_offset / (self.cargo_mass + self.group.node_mass)
            offset = com * quat_axis(quats[:, self.cargo_node], axis=2)
            correction = torch.linalg.cross(velocities[:, self.cargo_node, 3:], offset)
            self.net_velocity -= correction / self.group.n_nodes
        filtered = self.filtered_velocity.lerp(self.net_velocity, self.measurement_alpha)
        active = (self.progress_buf > 0) & ~self.reset_pending
        self.net_acceleration = torch.where(
            active[:, None], (filtered - self.filtered_velocity) / self.dt, 0.0
        )
        self.filtered_velocity = torch.where(active[:, None], filtered, self.net_velocity)
        self.position_error = (self.net_center - self.reference_position).norm(dim=1)
        self.velocity_error = (self.net_velocity - self.reference_velocity).norm(dim=1)

        drones = (self.current_min[:, :4] + self.current_max[:, :4]) / 2
        pair_deltas = drones[:, (0, 0, 0, 1, 1, 2)] - drones[:, (1, 2, 3, 2, 3, 3)]
        self.minimum_spacing = pair_deltas.norm(dim=-1).amin(1)
        self.assembly_width = self.current_max[..., 1].amax(1) - self.current_min[..., 1].amin(1)
        self.net_width = nodes[..., 1].amax(1) - nodes[..., 1].amin(1)
        self.net_sag = nodes[:, self.group.corner_indices, 2].mean(1) - nodes[..., 2].amin(1)
        if self.generated:
            angles = self.attitude_table[step]
            forward = torch.stack((angles[:, 2].cos(), angles[:, 2].sin()), dim=-1)
            right = torch.stack((-forward[:, 1], forward[:, 0]), dim=-1)
            corners = nodes[:, self.group.corner_indices]
            longitudinal = 0.5 * (corners[:, 1] + corners[:, 3] - corners[:, 0] - corners[:, 2])
            transverse = 0.5 * (corners[:, 0] + corners[:, 1] - corners[:, 2] - corners[:, 3])
            normal = torch.linalg.cross(longitudinal, transverse)
            normal = normal * torch.where(normal[:, 2:3] < 0, -1, 1)
            self.net_roll = torch.atan2(-(normal[:, :2] * right).sum(1), normal[:, 2])
            self.net_pitch = torch.atan2((normal[:, :2] * forward).sum(1), normal[:, 2])
            self.actual_tilt = torch.atan2(normal[:, :2].norm(dim=1), normal[:, 2])
            self.requested_attitude = angles
            self.lateral_error = ((self.net_center[:, :2] - self.reference_position[:, :2]) * right).sum(1)
            self.side_spacing = (drones[:, (1, 3)] - drones[:, (0, 2)]).norm(dim=-1)
            self.rotor_max = self.drone.throttle.amax(dim=(1, 2))

        lower = torch.minimum(self.current_min, self.previous_min)[:, None] - self.gate_offsets
        upper = torch.maximum(self.current_max, self.previous_max)[:, None] - self.gate_offsets
        near_plane = (lower[..., 0] <= self.post_radius) & (upper[..., 0] >= -self.post_radius)
        half = self.widths[None, :, None] / 2
        distance = torch.minimum(lower[..., 1] + half, half - upper[..., 1])
        eligible = (self.gate_numbers == self.next_gate[:, None]) & active[:, None]
        self.step_clearance = distance.masked_fill(~(near_plane & eligible[..., None]), float("inf")).amin(-1)
        self.clearance = torch.minimum(self.clearance, self.step_clearance)
        super()._update_gate_progress()

    def _shared_observation(self):
        return torch.cat((
            super()._shared_observation(),
            self.reference_position - self.net_center,
            self.reference_velocity - self.net_velocity,
            self.reference_acceleration,
            self.progress_buf[:, None] / self.reference_final_step,
            self.width_table[self.progress_buf.long().clamp(max=len(self.width_table) - 1), :1],
        ), dim=-1)

    def _mission_complete(self):
        crossed = super()._mission_complete()
        if self.use_legacy:
            return crossed & (self.progress_buf * self.dt >= self.trajectory_cfg.assessment.end_s)
        return crossed & (self.progress_buf >= self.reference_final_step)

    def _measure_maneuver(self, time, stage_success):
        entry, exit_time = self.reference.maneuver_times.tolist()
        during = (time >= entry) & (time <= exit_time)
        speed = self.filtered_velocity.norm(dim=1)
        curvature = (
            torch.linalg.cross(self.filtered_velocity, self.net_acceleration).norm(dim=1)
            / speed.clamp_min(0.35).pow(3)
        )
        indices = (curvature.nan_to_num().clamp(0, 2.0) * 50).long()[:, None]
        self.curvature_histogram.scatter_add_(1, indices, (during & (speed > 0.4)).float()[:, None])
        count = self.curvature_histogram.sum(1, keepdim=True)
        p95 = (self.curvature_histogram.cumsum(1) < count * 0.95).sum(1) / 50
        z = self.net_center[:, 2]
        vz = self.filtered_velocity[:, 2]
        roll = self.net_roll.rad2deg()
        tilt = self.actual_tilt.rad2deg()
        physical = torch.stack((z, -z, vz, -vz, -roll, roll, tilt,
                                -self.side_spacing[:, 0], -self.side_spacing[:, 1]), dim=1)
        self.maneuver_max = torch.maximum(self.maneuver_max, physical.masked_fill(~during[:, None], -float('inf')))
        top, negative_floor, climb, descent, negative_roll, positive_roll, tilt_peak, left, right = self.maneuver_max.unbind(1)
        requested_roll = self.requested_attitude[:, 0].rad2deg()
        banking = during & (requested_roll.abs() >= 8)
        agreement = (roll * requested_roll.sign()) >= 0.45 * requested_roll.abs()
        self.bank_counts += torch.stack((banking, banking & agreement), dim=1)
        bank_fraction = self.bank_counts[:, 1] / self.bank_counts[:, 0].clamp_min(1)
        recovered = self._recovery_condition(time, exit_time, tilt)
        self.recovery_hold = torch.where(recovered, self.recovery_hold + 1, 0)
        self.recovery_step = torch.where((self.recovery_step == 0) & (self.recovery_hold >= math.ceil(0.24 / self.dt)),
                                         self.progress_buf.long(), self.recovery_step)
        self.rotor_peak = torch.maximum(self.rotor_peak, self.rotor_max)
        self.actual_peak_speed = torch.maximum(self.actual_peak_speed, speed)
        self.maneuver_lateral_peak = torch.maximum(self.maneuver_lateral_peak, self.lateral_error.abs() * during)
        height = top + negative_floor
        expected_height = np.ptp(self.reference_metrics['height_range_m'])
        recovery_seconds = self.recovery_step * self.dt - exit_time
        success = ((height > 0.68 * expected_height) & (climb > 0.08) & (descent > 0.08)
                   & (self.actual_peak_speed > 0.86 * self.reference_metrics['peak_speed_m_s'])
                   & (self.recovery_step > 0) & (self.recovery_step * self.dt < self.wide_entry_s))
        if self.reference.path.level == 4:
            success &= bank_fraction > 0.60
            if self.reference.parameters['kind'] == 'figure_eight':
                success &= (negative_roll > 7) & (positive_roll > 7)
            else:
                success &= torch.maximum(negative_roll, positive_roll) > 9
        values = (self.actual_peak_speed, height, climb, descent, p95, self.maneuver_lateral_peak,
                  -left, -right, -negative_roll, positive_roll, tilt_peak, bank_fraction,
                  torch.where(self.recovery_step > 0, recovery_seconds, 0.0), self.rotor_peak, success & stage_success)
        return success, values

    def _recovery_condition(self, time, exit_time, tilt):
        return (time >= exit_time) & (self.lateral_error.abs() < 0.25) & (tilt < 9)

    def _compute_reward_and_done(self):
        result = super()._compute_reward_and_done()
        stats = result["stats"]
        criteria = self.trajectory_cfg.assessment
        time = self.progress_buf * self.dt
        assess = (time >= self.assessment_start) & (time <= self.assessment_end)
        errors = torch.stack((self.position_error, self.velocity_error), dim=1)
        self.samples += assess.long()
        self.error_sums += torch.where(assess[:, None], errors.square(), 0.0)
        self.error_peaks = torch.maximum(self.error_peaks, torch.where(assess[:, None], errors, 0.0))
        startup = time < self.assessment_start
        flight_attachment = torch.where(startup, 0.0, self.attachment_error)
        physical = torch.stack((
            self.attachment_error, flight_attachment, self.net_width, self.assembly_width, self.net_sag,
        ), dim=1)
        self.assembly_peaks = torch.maximum(self.assembly_peaks, physical)
        direction = torch.nn.functional.normalize(self.reference_velocity, dim=-1) if self.generated else self.heading
        progress = (self.filtered_velocity * direction).sum(1)
        self.assembly_minima = torch.minimum(self.assembly_minima, torch.stack((
            torch.where(assess, progress, float("inf")), self.minimum_spacing,
        ), dim=1))
        rmse_position, rmse_velocity = (self.error_sums / self.samples[:, None].clamp_min(1)).sqrt().unbind(1)
        pos_peak, vel_peak = self.error_peaks.unbind(1)
        progress_min, spacing_min = self.assembly_minima.unbind(1)
        attachment_max, flight_attachment_max, net_width, assembly_width, sag = self.assembly_peaks.unbind(1)
        gate_1, gate_2 = self.clearance.unbind(1)
        stage_success = stats["stage_success"][:, 0].bool()
        checks = torch.stack((
            assess & (self.position_error > criteria.position_peak_m),
            assess & (progress < criteria.minimum_progress_m_s),
            self.minimum_spacing < criteria.spacing_min_m,
            (startup & (self.attachment_error > criteria.maximum_startup_attachment_m))
            | (flight_attachment > criteria.maximum_attachment_m),
            self.step_clearance.amin(1) < criteria.minimum_clearance_m,
            stage_success & (rmse_position > criteria.position_rmse_m),
            stage_success & (rmse_velocity > criteria.velocity_rmse_m_s),
            stage_success & (time < self.assessment_end),
        ), dim=1)
        if self.generated:
            maneuver_success, maneuver_values = self._measure_maneuver(time, stage_success)
            checks = torch.cat((checks, (assess & (self.velocity_error > criteria.velocity_peak_m_s))[:, None],
                                (stage_success & ~maneuver_success)[:, None]), dim=1)
        new_failure = (self.first_failure_code == 0) & checks.any(1)
        code = checks.long().argmax(1) + 1
        self.first_failure_step = torch.where(new_failure, self.progress_buf.long(), self.first_failure_step)
        self.first_failure_code = torch.where(new_failure, code, self.first_failure_code)
        complete = stage_success & (self.first_failure_code == 0) & torch.isfinite(self.clearance).all(1)
        values = (
            rmse_position, pos_peak, rmse_velocity, vel_peak, progress_min, spacing_min,
            attachment_max, flight_attachment_max, net_width, assembly_width, sag, gate_1, gate_2, self.samples,
            stage_success & bool(self.cargo_mass), self.first_failure_step, self.first_failure_code, complete,
        )
        for key, value in zip(self.tracking_metrics, values):
            self.stats[key][:, 0] = value.nan_to_num(posinf=0.0, neginf=0.0)
            stats[key][:, 0] = self.stats[key][:, 0]
        if self.generated:
            for key, value in zip(self.maneuver_metrics, maneuver_values):
                self.stats[key][:, 0] = value.nan_to_num(posinf=0.0, neginf=0.0)
                stats[key][:, 0] = self.stats[key][:, 0]
        shaping = -0.28 * errors[:, 0].nan_to_num().clamp_max(2).square()
        shaping -= 0.045 * errors[:, 1].nan_to_num().clamp_max(2).square()
        result["agents", "reward"] = result["agents", "reward"] + shaping[:, None, None]
        self.stats["return"] += shaping[:, None]
        stats["return"][:, 0] = self.stats["return"][:, 0]
        return result
