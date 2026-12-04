"""Three-gate transport with measured contraction and re-expansion."""

import torch

from .gate_geometry import gate_sweep
from .net_gate_course import NetGateCourse


class NetGateFormation(NetGateCourse):
    _observation_size = 48
    _action_size = 4
    _extra_stats = (
        *NetGateCourse._extra_stats,
        "formation_success",
        "complete_success",
        *(
            f"gate_{i}_{key}"
            for i in range(1, 4)
            for key in ("formation", "clearance", "width", "pair")
        ),
    )

    def __init__(self, cfg, headless):
        self.width_values = tuple(float(value) for value in cfg.task.gate_widths)
        if len(self.width_values) != 3 or min(self.width_values) <= 0:
            raise ValueError("Three positive gate widths are required")
        super().__init__(cfg, headless)
        self.widths = self.gates.new_tensor(self.width_values)
        self.posts = self.gates.new_tensor([self._post_offsets(i) for i in range(3)])[None, :, None]
        shape = (self.num_envs, 3)
        self.hold_count = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.entered = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.formation_ok = torch.zeros_like(self.entered)
        self.entry_width = torch.zeros_like(self.hold_count, dtype=torch.float)
        self.entry_pair = torch.zeros_like(self.entry_width)
        self.clearance = torch.full_like(self.entry_width, float("inf"))
        self.shape_command = torch.zeros(self.num_envs, device=self.device)

    def _post_offsets(self, index):
        half = self.width_values[index] / 2 + self.post_radius
        return -half, half

    def _reset_idx(self, env_ids):
        self.hold_count[env_ids] = 0
        self.entered[env_ids] = False
        self.formation_ok[env_ids] = False
        self.entry_width[env_ids] = 0
        self.entry_pair[env_ids] = 0
        self.clearance[env_ids] = float("inf")
        self.shape_command[env_ids] = 0
        super()._reset_idx(env_ids)

    def _pre_sim_step(self, tensordict):
        action = tensordict["agents", "action"].nan_to_num(nan=0.0).clamp(-1, 1)
        self.shape_command = action[..., 3].mean(1)
        super()._pre_sim_step(tensordict.clone(False).set(("agents", "action"), action[..., :3]))

    def _formation_offsets(self):
        task = self.cfg.task
        if task.formation_mode == "expanded":
            return self.formation
        if task.formation_mode == "compressed":
            shrink = torch.ones_like(self.shape_command)
        else:
            x = self.command_position[..., 0].mean(1)
            contraction = ((x - self.gates[0, 0] - 2.0) / task.transition_length).clamp(0, 1)
            expansion = ((x - self.gates[1, 0] - 2.0) / task.transition_length).clamp(0, 1)
            shrink = contraction.square() * (3 - 2 * contraction)
            shrink -= expansion.square() * (3 - 2 * expansion)
        scale = 1 - (1 - task.compressed_scale) * shrink
        scale += self.shape_command * task.shape_residual
        target = self.formation.clone()
        target[..., 1] *= scale[:, None]
        return target

    def _sweep_gates(self):
        return gate_sweep(
            self.previous_min[:, None] - self.gate_offsets,
            self.previous_max[:, None] - self.gate_offsets,
            self.current_min[:, None] - self.gate_offsets,
            self.current_max[:, None] - self.gate_offsets,
            self.posts,
            self.post_radius,
            self.post_height,
        )

    def _update_gate_progress(self):
        task = self.cfg.task
        self.extent = self.current_max.amax(1) - self.current_min.amin(1)
        drones = (self.current_min[:, :4] + self.current_max[:, :4]) / 2
        self.pair_distances = (drones[:, :2] - drones[:, 2:]).norm(dim=-1)
        self.minimum_spacing = (
            (drones[:, (0, 0, 0, 1, 1, 2)] - drones[:, (1, 2, 3, 2, 3, 3)]).norm(dim=-1).amin(1)
        )
        spread = (self.pair_distances.amin(1) >= task.expanded_pair_min) & (
            self.extent[:, 1] >= task.expanded_width_min
        )
        compact = (self.pair_distances.amax(1) <= task.compressed_pair_max) & (
            self.extent[:, 1] <= task.compressed_width_max
        )
        shape_valid = torch.stack((spread, compact, spread), dim=1)
        lower = torch.minimum(self.current_min, self.previous_min)[:, None] - self.gate_offsets
        upper = torch.maximum(self.current_max, self.previous_max)[:, None] - self.gate_offsets
        at_gate = (lower[..., 0] <= self.post_radius) & (upper[..., 0] >= -self.post_radius)
        half = self.widths[None, :, None] / 2
        side_clearance = torch.minimum(lower[..., 1] + half, half - upper[..., 1])
        step_clearance = side_clearance.masked_fill(~at_gate, float("inf")).amin(-1)
        eligible = (self.gate_numbers == self.next_gate[:, None]) & ~self.reset_pending[:, None]
        eligible &= ~self.contact[:, None] & ~self.invalid[:, None]
        crossing = at_gate.any(-1) & eligible
        first = crossing & ~self.entered
        self.entry_width = torch.where(first, self.extent[:, 1, None], self.entry_width)
        self.entry_pair = torch.where(first, self.pair_distances.mean(1)[:, None], self.entry_pair)
        self.clearance = torch.minimum(
            self.clearance, step_clearance.masked_fill(~eligible, float("inf"))
        )
        self.formation_ok = torch.where(
            first, self.hold_count >= task.hold_steps, self.formation_ok
        )
        self.formation_ok &= ~crossing | (shape_valid & (step_clearance >= task.minimum_clearance))
        self.hold_count = torch.where(eligible & shape_valid, self.hold_count + 1, 0)
        self.entered |= crossing
        super()._update_gate_progress()

    def _shared_observation(self):
        current = self.next_gate.clamp(max=2)
        following = (current + 1).clamp(max=2)
        return torch.cat(
            (
                super()._shared_observation(),
                (self.gates[following] - self.net_center[:, :2]) / 12,
                self.widths[current, None] / 4,
                self.widths[following, None] / 4,
                self.extent / 4,
                self.pair_distances.mean(1)[:, None],
            ),
            dim=-1,
        )

    def _compute_reward_and_done(self):
        result = super()._compute_reward_and_done()
        stats = result["stats"]
        formation_at_gate = self.formation_ok & (self.gate_numbers < self.next_gate[:, None])
        formation_success = formation_at_gate.all(1)
        complete = formation_success & stats["stage_success"][:, 0].bool()
        stats["formation_success"][:, 0] = formation_success
        stats["complete_success"][:, 0] = complete
        for column in range(3):
            index = column + 1
            stats[f"gate_{index}_formation"][:, 0] = formation_at_gate[:, column]
            stats[f"gate_{index}_width"][:, 0] = self.entry_width[:, column]
            stats[f"gate_{index}_pair"][:, 0] = self.entry_pair[:, column]
            stats[f"gate_{index}_clearance"][:, 0] = self.clearance[:, column].nan_to_num(
                posinf=0.0
            )
        first_shape_failure = (~formation_at_gate).long().argmax(1) + 1
        shape_only_failure = stats["stage_success"][:, 0].bool() & ~formation_success
        stats["failed_gate"][:, 0] = torch.where(
            shape_only_failure, first_shape_failure, stats["failed_gate"][:, 0]
        )
        bonus = complete.float() * 5.0
        result["agents", "reward"] = result["agents", "reward"] + bonus[:, None, None]
        self.stats["return"] += bonus[:, None]
        stats["return"][:, 0] = self.stats["return"][:, 0]
        return result
