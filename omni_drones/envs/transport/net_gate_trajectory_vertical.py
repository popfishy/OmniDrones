"""Vertical tracking and measured formation deformation in the two-gate course."""

import torch

from omni_drones.utils.torch import quat_axis

from .net_gate_trajectory import NetGateTrajectory
from .vertical_trajectory import VerticalTrajectory


class NetGateTrajectoryVertical(NetGateTrajectory):
    vertical_metrics = (
        'climb_s', 'descent_s', 'flight_path_angle_deg', 'height_rmse_m', 'height_peak_m',
        'vertical_speed_rmse_m_s', 'vertical_speed_peak_m_s', 'vertical_accel_peak_m_s2',
        'fore_aft_gap_peak_m', 'left_right_gap_peak_m', 'net_pitch_peak_deg',
        'pitch_rmse_deg', 'roll_rmse_deg', 'plane_sag_mean_m', 'plane_sag_peak_m',
        'minimum_projected_area_m2', 'coupling_saturation_ratio', 'recovery_distance_m',
        'tilt_onset_delay_s', 'climb_target_met', 'descent_target_met', 'pose_target_met',
        'assembly_ceiling_peak_m',
    )
    _extra_stats = (*NetGateTrajectory._extra_stats, *vertical_metrics)

    def __init__(self, cfg, headless):
        super().__init__(cfg, headless)
        self.vertical_cfg = cfg.task.trajectory.vertical_assessment
        self.axis_errors = self.gates.new_zeros((self.num_envs, 4))
        self.axis_peaks = self.gates.new_zeros((self.num_envs, 2))
        self.vertical_peaks = self.gates.new_zeros((self.num_envs, 6))
        self.samples_vertical = self.gates.new_zeros(self.num_envs)
        self.run_length = self.gates.new_zeros((self.num_envs, 2))
        self.longest = self.run_length.clone()
        self.pose_counts = self.run_length.clone()
        self.projected_minimum = self.gates.new_full((self.num_envs,), float('inf'))
        self.sag_sum = self.gates.new_zeros(self.num_envs)
        self.saturated_samples = self.gates.new_zeros(self.num_envs)
        self.recovery_x = self.gates.new_zeros(self.num_envs)
        self.ceiling_peak = self.recovery_x.clone()
        self.pitch_onset = self.gates.new_zeros(self.num_envs)
        # Quintic smoothstep crosses half amplitude at the temporal midpoint.
        self.pitch_reference_onset = 0.5 * (self.reference.pose_begin + self.reference.climb_window[0] + 0.35)
        self.maneuver_end_x = float(self.reference.x(self.reference.maneuver_times[1]))
        # Net topology is a row-major square, consistent with the tree model.
        indexes = torch.arange(self.group.n_nodes, device=self.device).view(self.group.net_rows, self.group.net_cols)
        self.mesh_a = indexes[:-1, :-1].flatten()
        self.mesh_b = indexes[:-1, 1:].flatten()
        self.mesh_c = indexes[1:, :-1].flatten()
        self.mesh_d = indexes[1:, 1:].flatten()
        self.group.collect_coupling_load = True

    def _build_generated_reference(self, task):
        return VerticalTrajectory(task)

    def _reset_idx(self, env_ids):
        for metric in (self.axis_errors, self.axis_peaks, self.vertical_peaks, self.samples_vertical,
                       self.run_length, self.longest, self.pose_counts, self.sag_sum,
                       self.saturated_samples, self.recovery_x, self.pitch_onset, self.ceiling_peak):
            metric[env_ids] = 0
        self.projected_minimum[env_ids] = float('inf')
        super()._reset_idx(env_ids)

    def _update_gate_progress(self):
        super()._update_gate_progress()
        step = self.progress_buf.long().clamp(max=len(self.reference_table) - 1)
        self.drone_heights = (self.current_min[:, :4, 2] + self.current_max[:, :4, 2]) / 2
        self.gap = self._height_gaps(self.drone_heights)
        self.gap_reference = self._height_gaps(self.formation_table[step, 0, :, 2])
        nodes, _, ropes, rope_rot = self._link_poses()
        corners = nodes[:, self.group.corner_indices]
        horizontal = corners[:, 1] + corners[:, 3] - corners[:, 0] - corners[:, 2]
        across = corners[:, 0] + corners[:, 1] - corners[:, 2] - corners[:, 3]
        normal = torch.nn.functional.normalize(torch.linalg.cross(horizontal, across), dim=-1)
        normal = torch.where(normal[:, 2:3] >= 0, normal, -normal)
        self.plane_sag = ((corners.mean(1) - self.net_center) * normal).sum(-1)
        a, b = nodes[:, self.mesh_a], nodes[:, self.mesh_b]
        c, d = nodes[:, self.mesh_c], nodes[:, self.mesh_d]
        # Signed projection allows folded triangles to cancel instead of counting overlap twice.
        triangles = torch.cat((torch.linalg.cross(b - a, c - a), torch.linalg.cross(c - d, b - d)), dim=1)
        projection = (triangles * normal[:, None]).sum(-1)
        self.projected_area = projection.sum(1).abs() / 2
        winding = projection.sum(1, keepdim=True).sign()
        self.inverted_triangle_fraction = (projection * winding < 0).to(nodes.dtype).mean(1)
        tips = ropes[:, :, -1] + quat_axis(rope_rot[:, :, -1].reshape(-1, 4), axis=0).reshape_as(corners) * (
            self.group.rope_link_length / 4 + self.group.rope_link_radius
        )
        self.tether_offset = (corners - tips).norm(dim=-1)
        velocity = self.filtered_velocity
        self.flight_path_angle = torch.atan2(velocity[:, 2], velocity[:, :2].norm(dim=-1)).rad2deg()

    @staticmethod
    def _height_gaps(heights):
        a, b, c, d = heights.unbind(1)
        return torch.stack(((a + c - b - d) / 2, (a + b - c - d) / 2), dim=1)

    def _recovery_condition(self, time, exit_time, tilt):
        near_altitude = (self.net_center[:, 2] - self.reference_position[:, 2]).abs() < 0.25
        slow_vertical = self.filtered_velocity[:, 2].abs() < 0.25
        return super()._recovery_condition(time, exit_time, tilt) & near_altitude & slow_vertical

    def _measure_maneuver(self, time, stage_success):
        # Use the transport measurements for comparison, with independent acceptance checks below.
        recovered_before = self.recovery_step.clone()
        _, general = super()._measure_maneuver(time, stage_success)
        cfg = self.vertical_cfg
        begin, end = self.reference.maneuver_times
        during = (time >= begin) & (time <= end)
        velocity = self.filtered_velocity[:, 2]
        just_recovered = (recovered_before == 0) & (self.recovery_step > 0)
        self.recovery_x = torch.where(just_recovered, self.net_center[:, 0], self.recovery_x)
        windows = [self.reference.climb_window, self.reference.descent_window]
        demands = [self.reference.parameters['climb_m_s'], self.reference.parameters['descent_m_s']]
        satisfied = []
        for idx, window in enumerate(windows):
            if window is None:
                satisfied.append(torch.zeros_like(during))
                continue
            # A short extension captures the physical lag without mixing in the next maneuver.
            first, last = window
            speed = velocity if idx == 0 else -velocity
            satisfied.append((time >= first) & (time <= last + 0.16) & (speed >= cfg.speed_fraction * demands[idx]))
        reached = torch.stack(satisfied, dim=1)
        self.run_length = torch.where(reached, self.run_length + 1, 0)
        self.longest = torch.maximum(self.longest, self.run_length)
        climb_s, descent_s = (self.longest * self.dt).unbind(1)
        z_error = (self.net_center[:, 2] - self.reference_position[:, 2]).abs()
        vz_error = (self.net_velocity[:, 2] - self.reference_velocity[:, 2]).abs()
        roll, pitch = self.net_roll.rad2deg(), self.net_pitch.rad2deg()
        roll_ref, pitch_ref = self.requested_attitude[:, :2].rad2deg().unbind(1)
        # The plane normal's pitch convention is shared with the body Euler reference.
        errors = torch.stack((z_error, vz_error, pitch - pitch_ref, roll - roll_ref), dim=1)
        self.axis_errors += errors.square() * during[:, None]
        self.axis_peaks = torch.maximum(self.axis_peaks, errors[:, :2] * during[:, None])
        self.samples_vertical += during
        rms = (self.axis_errors / self.samples_vertical.clamp_min(1)[:, None]).sqrt()
        self.sag_sum += self.plane_sag * during
        self.saturated_samples += self.group.last_coupling_saturated.float().mean(1) * during
        self.projected_minimum = torch.minimum(self.projected_minimum, self.projected_area.masked_fill(~during, float('inf')))
        self.ceiling_peak = torch.maximum(self.ceiling_peak, self.current_max[:, :, 2].amax(1))
        self.vertical_peaks = torch.maximum(self.vertical_peaks, torch.stack((
            self.flight_path_angle.abs(), self.net_acceleration[:, 2].abs(), self.gap[:, 0].abs(),
            self.gap[:, 1].abs(), pitch.abs(), self.plane_sag.abs(),
        ), dim=1) * during[:, None])
        angles = torch.stack((pitch, roll), dim=1)
        angle_refs = torch.stack((pitch_ref, roll_ref), dim=1)
        target_angles = self.gates.new_tensor([self.reference.parameters['pitch_deg'], self.reference.parameters['roll_deg']])
        minimum = self.gates.new_tensor([cfg.pitch_min_fraction, cfg.roll_min_fraction])
        active_pose = during[:, None] & (angle_refs.abs() >= target_angles.abs() * 0.72) & (target_angles.abs() > 0)
        follows_pose = (angles * angle_refs.sign() >= angle_refs.abs() * minimum)
        follows_gap = self.gap * self.gap_reference.sign() >= self.gap_reference.abs() * cfg.height_difference_min_fraction
        self.pose_counts += active_pose & follows_pose & follows_gap
        pose_met = ((self.pose_counts * self.dt >= cfg.hold_min_s) | (target_angles == 0)).all(1)
        pitch_crossed = during & (target_angles[0].abs() > 0) & (pitch * target_angles[0].sign() >= 0.5 * target_angles[0].abs())
        self.pitch_onset = torch.where((self.pitch_onset == 0) & pitch_crossed, time, self.pitch_onset)
        climb_met = climb_s >= cfg.hold_min_s
        descent_met = (descent_s >= cfg.hold_min_s) if self.reference.descent_window else torch.ones_like(climb_met)
        recovered = (self.recovery_step > 0) & (self.recovery_step * self.dt < self.wide_entry_s)
        success = climb_met & descent_met & pose_met & recovered & (rms[:, 0] <= cfg.height_rmse_m) & (rms[:, 1] <= cfg.speed_rmse_m_s)
        angle, accel, fore_aft, left_right, peak_pitch, sag = self.vertical_peaks.unbind(1)
        recovery_s = torch.where(recovered, self.recovery_step * self.dt - end, 0.0)
        values = (climb_s, descent_s, angle, rms[:, 0], self.axis_peaks[:, 0], rms[:, 1], self.axis_peaks[:, 1],
                  accel, fore_aft, left_right, peak_pitch, rms[:, 2], rms[:, 3],
                  self.sag_sum / self.samples_vertical.clamp_min(1), sag, self.projected_minimum,
                  self.saturated_samples / self.samples_vertical.clamp_min(1),
                  torch.where(recovered, self.recovery_x - self.maneuver_end_x, 0.0),
                  torch.where(self.pitch_onset > 0, self.pitch_onset - self.pitch_reference_onset, 0.0),
                  climb_met, descent_met, pose_met, self.ceiling_peak)
        self.vertical_values = values
        return success, (*general[:12], recovery_s, general[-2], success & stage_success)

    def _compute_reward_and_done(self):
        result = super()._compute_reward_and_done()
        for key, value in zip(self.vertical_metrics, self.vertical_values):
            self.stats[key][:, 0] = value.nan_to_num(posinf=0.0, neginf=0.0)
            result['stats', key][:, 0] = self.stats[key][:, 0]
        return result
