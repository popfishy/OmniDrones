"""Four Hummingbirds carry an empty suspended net through a single static gate."""

import logging
from pathlib import Path

import omni.usd
import torch
from pxr import UsdGeom
from tensordict import TensorDict
from torchrl.data import BoundedTensorSpec, CompositeSpec, UnboundedContinuousTensorSpec

from omni_drones.envs.isaac_env import AgentSpec, IsaacEnv
from omni_drones.envs.net_capture.tree_utils import NetCaptureTreeCfg, NetCaptureTreeGroup
from omni_drones.robots.drone import MultirotorBase
from omni_drones.robots.robot import ASSET_PATH
from omni_drones.utils.torch import quat_axis

from .gate_geometry import gate_transition


class NetGate(IsaacEnv):
    drone_envelope_radius_m = 0.29

    def __init__(self, cfg, headless):
        self.defer_render = True
        self.training_frames = 0
        self.fixed_starts = None
        super().__init__(cfg, headless)
        self.group.initialize()
        self.controller = self.controller.to(self.device)
        if hasattr(self, "post_centers_y"):
            self.post_y = torch.tensor(self.post_centers_y, device=self.device)
        self.agent_ids = torch.eye(4, device=self.device).expand(self.num_envs, -1, -1)
        self.hover_position = self.drone.get_state()[..., :3].clone()
        self.formation = self.hover_position - self.hover_position.mean(dim=1, keepdim=True)
        self.command_position = self.hover_position.clone()
        self.command_velocity = torch.zeros_like(self.hover_position)
        self.last_action = torch.zeros_like(self.hover_position)
        self.yaw = torch.zeros_like(self.hover_position[..., :1])
        self.load_acceleration = torch.zeros_like(self.hover_position)
        suspended_mass = (
            self.group.n_nodes - 4
        ) * self.group.node_mass + 4 * self.group.corner_mass
        suspended_mass += 4 * self.group.rope_links * self.group.rope_link_mass
        self.load_acceleration[..., 2] = (
            abs(cfg.sim.gravity[2]) * suspended_mass / (4 * self.controller.mass)
        )
        self.speed_scale = torch.tensor(cfg.task.residual_speed, device=self.device)
        self.net_edges = self.group.visual_edge_indices.reshape(-1, 2)
        self.reset_views = (self.group._view, self.group.net_articulation_view)
        # A bent D6 articulation can read back the same generalized coordinates
        # and still reconstruct a different set of link poses in PhysX 4.1.
        # Restore the authored, unloaded joint configuration and let it sag under load.
        self.reset_templates = [
            (
                *view.get_world_poses(clone=True),
                view.get_joint_positions(clone=True),
                torch.zeros_like(view.get_velocities()),
                torch.zeros_like(view.get_joint_velocities()),
            )
            for view in self.reset_views
        ]
        self.template_nodes, self.template_tethers, self.template_drones = (
            self._relative_positions()
        )
        nodes, _, tethers, orientations = self._link_poses()
        lower, upper = self._bounds(self.hover_position, nodes, tethers, orientations)
        self.previous_min, self.previous_max = lower.clone(), upper.clone()
        self.previous_x = nodes[..., 0].mean(-1)
        self.start_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self.contact = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.invalid = torch.zeros_like(self.contact)
        self.reset_pending = torch.zeros_like(self.contact)
        if hasattr(self, "opening_width"):
            width = upper[..., 1].amax(-1) - lower[..., 1].amin(-1)
            logging.info(
                "NetGate occupied width %.3f m, centered nominal clearance %.3f m per side",
                width.max().item(), (self.opening_width - width.max().item()) / 2,
            )

    def _spawn_assembly(self, spawn_x=0.0):
        task = self.cfg.task
        self.drone, self.controller = MultirotorBase.make(
            task.drone_model.name, task.drone_model.controller
        )
        self.group = NetCaptureTreeGroup(
            drone=self.drone,
            cfg=NetCaptureTreeCfg(
                net_rows=6,
                net_cols=6,
                net_spacing=0.25,
                rope_link_length=0.1,
                solver_position_iteration_count=self.cfg.task.get('net_position_iterations', 16),
                solver_velocity_iteration_count=self.cfg.task.get('net_velocity_iterations', 4),
            ),
        )
        self.group.spawn(translations=[(spawn_x, 0.0, 3.0)])

    def _design_scene(self):
        task = self.cfg.task
        stage = omni.usd.get_context().get_stage()
        gate_path = self.template_env_ns + "/Gate"
        gate_asset = Path(ASSET_PATH) / "usd/net_gate.usda"
        gate = UsdGeom.Xform.Define(stage, gate_path)
        gate.GetPrim().GetReferences().AddReference(str(gate_asset))
        left, right = [UsdGeom.Cylinder.Get(stage, f"{gate_path}/Post{i}") for i in (1, 2)]
        self.post_centers_y = tuple(post.GetOrderedXformOps()[0].Get()[1] for post in (left, right))
        self.post_radius = left.GetRadiusAttr().Get()
        self.post_height = left.GetHeightAttr().Get()
        self.opening_width = self.post_centers_y[1] - self.post_centers_y[0] - 2 * self.post_radius
        for name, x, color in (
            ("Start", task.start_x, (0.2, 0.5, 0.9)),
            ("Finish", task.finish_x, (0.3, 0.8, 0.4)),
        ):
            line = UsdGeom.Cube.Define(stage, f"{gate_path}/{name}")
            line.CreateSizeAttr(1.0)
            line.AddTranslateOp().Set((float(x), 0.0, 0.006))
            line.AddScaleOp().Set((0.06, self.opening_width, 0.01))
            line.CreateDisplayColorAttr([color])
        self._spawn_assembly()

    def _post_clone(self, spawn_x=0.0):
        # GridCloner does not preserve all five articulations of this assembly.
        if self.num_envs == 1:
            return
        stage = omni.usd.get_context().get_stage()
        paths = self.envs_prim_paths[1:]
        for path in paths:
            stage.OverridePrim(f"{path}/{self.group.name}_0").SetActive(False)
        self.group.spawn(
            translations=[(spawn_x, 0.0, 3.0)] * len(paths),
            prim_paths=[f"{path}/{self.group.name}_1" for path in paths],
        )
        self.group.n = self.drone.n = 4

    def _set_specs(self):
        continuous = UnboundedContinuousTensorSpec
        self.observation_spec = (
            CompositeSpec(
                {
                    "agents": {
                        "observation": continuous((4, self._observation_size)),
                        "observation_central": continuous((4 * self._observation_size,)),
                    },
                    "stats": {
                        name: continuous((1,))
                        for name in (
                            "return",
                            "episode_len",
                            "stage_success",
                            "failure",
                            "contact",
                            "invalid_crossing",
                            "unstable",
                            "timeout",
                            "attachment_error",
                            "net_x",
                            *self._extra_stats,
                        )
                    },
                }
            )
            .expand(self.num_envs)
            .to(self.device)
        )
        self.action_spec = (
            CompositeSpec({"agents": {"action": BoundedTensorSpec(-1, 1, (4, self._action_size))}})
            .expand(self.num_envs)
            .to(self.device)
        )
        self.reward_spec = (
            CompositeSpec({"agents": {"reward": continuous((4, 1))}})
            .expand(self.num_envs)
            .to(self.device)
        )
        self.agent_spec["drone"] = AgentSpec(
            "drone",
            4,
            observation_key=("agents", "observation"),
            state_key=("agents", "observation_central"),
            action_key=("agents", "action"),
            reward_key=("agents", "reward"),
        )
        self.stats = self.observation_spec["stats"].zero()

    _observation_size = 37
    _action_size = 3
    _extra_stats = ()

    def set_curriculum_frames(self, frames):
        self.training_frames = int(frames)

    def _sample_starts(self, env_ids):
        if self.fixed_starts is not None:
            return self.fixed_starts[env_ids]
        task = self.cfg.task
        starts = torch.zeros(len(env_ids), 2, device=self.device)
        if not self.training or self.training_frames >= task.centered_frames:
            starts = 2 * torch.rand_like(starts) - 1
            starts *= starts.new_tensor([task.start_x_jitter, task.start_y_jitter])
        starts[:, 0] += task.start_x
        return starts

    def _reset_idx(self, env_ids):
        self.group._reset_idx(env_ids)
        starts = self._sample_starts(env_ids)
        self.start_xy[env_ids] = starts
        offset = self._reset_offset(env_ids, starts).unsqueeze(1)
        for view, (pos, rot, joints, zero_vel, zero_joint_vel) in zip(
            self.reset_views, self.reset_templates
        ):
            view.set_world_poses(pos[env_ids] + offset, rot[env_ids], env_ids)
            view.set_joint_positions(joints[env_ids], env_ids)
            view.set_velocities(zero_vel[env_ids], env_ids)
            view.set_joint_velocities(zero_joint_vel[env_ids], env_ids)
        # PhysX Direct GPU queues root and DOF writes, so refresh the dependent
        # links before sampling corners or computing the first forces.
        self.sim.physics_sim_view.update_articulations_kinematic()
        self.command_position[env_ids] = self.hover_position[env_ids] + offset
        self.command_velocity[env_ids] = 0
        self.last_action[env_ids] = 0
        self.contact[env_ids] = False
        self.invalid[env_ids] = False
        self.stats[env_ids] = 0.0
        self.reset_pending[env_ids] = True
        self._apply_control()

    def _reset_offset(self, env_ids, starts):
        return torch.nn.functional.pad(starts, (0, 1))

    def _apply_control(self):
        state = self.drone.get_state()[..., :13]
        commands = self.controller.compute(
            state,
            target_pos=self.command_position,
            target_vel=self.command_velocity,
            target_acc=self._target_acceleration(),
            target_yaw=self.yaw,
        )
        self.drone.apply_action(commands.nan_to_num(nan=-1.0).clamp(-1, 1))
        self._apply_payload_forces()

    def _target_acceleration(self):
        return self.load_acceleration

    def _apply_payload_forces(self):
        self.group.apply_net_forces()

    def _pre_sim_step(self, tensordict):
        self.last_action = tensordict["agents", "action"].nan_to_num(nan=0.0).clamp(-1, 1)
        desired = self.last_action * self.speed_scale
        desired += self._reference_velocity()
        # A shared moving reference preserves corner assignments. Mean agent
        # commands move the team and the deviations adjust the four corners.
        desired_centre = desired.mean(1, keepdim=True)
        offsets = self.command_position - self.command_position.mean(1, keepdim=True)
        desired = (
            desired_centre
            + 0.55 * (desired - desired_centre)
            + 1.8 * (self._formation_offsets() - offsets)
        )
        self.command_velocity += (desired - self.command_velocity).clamp(
            -1.6 * self.dt, 1.6 * self.dt
        )
        self.command_position += self.command_velocity * self.dt
        self._apply_control()

    def _reference_velocity(self):
        return self.command_velocity.new_tensor([self.cfg.task.forward_speed, 0, 0])

    def _formation_offsets(self):
        return self.formation

    def _post_sim_step(self, tensordict):
        if self._should_render(0):
            self.group.update_visual_grid(self.debug_draw)
            self.sim.render()

    def _link_poses(self):
        nodes, node_rot = self.group.net_nodes_view.get_world_poses(clone=False)
        ropes, rope_rot = self.group.rope_segs_view.get_world_poses(clone=False)
        origins = self.envs_positions[:, None, :]
        return nodes - origins, node_rot, ropes - origins[:, None], rope_rot

    def _relative_positions(self):
        nodes, _, ropes, _ = self._link_poses()
        drones = self.drone.get_state()[..., :3]
        centre = drones.mean(1, keepdim=True)
        return nodes - centre, ropes - centre[:, None], drones - centre

    def _bounds(self, drones, nodes, ropes, rope_rot):
        # A 0.29 m sphere encloses the Hummingbird and its spinning propellers.
        drone_radius = self.drone_envelope_radius_m
        half_axis = (
            quat_axis(rope_rot.flatten(0, 2), axis=0).reshape_as(ropes)
            * self.group.rope_link_length
            / 4
        )
        rope_extent = (half_axis.abs() + self.group.rope_link_radius).flatten(1, 2)
        ropes = ropes.flatten(1, 2)
        edge_start = nodes[:, self.net_edges[:, 0]]
        edge_end = nodes[:, self.net_edges[:, 1]]
        edge_min = torch.minimum(edge_start, edge_end) - 0.02
        edge_max = torch.maximum(edge_start, edge_end) + 0.02
        return (
            torch.cat((drones - drone_radius, ropes - rope_extent, edge_min), dim=1),
            torch.cat((drones + drone_radius, ropes + rope_extent, edge_max), dim=1),
        )

    def _compute_state_and_obs(self):
        drone_state = self.drone.get_state()
        nodes, _, ropes, rope_rot = self._link_poses()
        self.current_min, self.current_max = self._bounds(
            drone_state[..., :3], nodes, ropes, rope_rot
        )
        net_center = nodes.mean(1)
        self.net_center = net_center
        corner_delta = nodes[:, self.group.corner_indices] - ropes[:, :, -1]
        rope_tip = quat_axis(rope_rot[:, :, -1].reshape(-1, 4), axis=0).reshape_as(corner_delta)
        attachment = corner_delta - rope_tip * (
            self.group.rope_link_length / 4 + self.group.rope_link_radius
        )
        self.attachment_error = attachment.norm(dim=-1).amax(dim=-1)
        self.net_speed = (
            self.group.net_nodes_view.get_velocities(clone=False)[..., :3].norm(dim=-1).amax(-1)
        )
        self.drone_speed = self.drone.get_velocities(clone=False)[..., :3].norm(dim=-1).amax(-1)
        self.virtual_error = self.group.virtual_edge_errors().amax(-1)
        self._update_gate_progress()
        self.previous_min = self.current_min.clone()
        self.previous_max = self.current_max.clone()
        self.previous_x = torch.where(self.reset_pending, net_center[:, 0], self.previous_x)
        self.reset_pending.zero_()
        shared = self._shared_observation()
        observations = torch.cat(
            (
                drone_state[..., :19],
                attachment * 4,
                (self.command_position - drone_state[..., :3]) * 2,
                self.command_velocity,
                shared[:, None].expand(-1, 4, -1),
                self.agent_ids,
            ),
            dim=-1,
        )
        self.finite = (
            torch.isfinite(observations).all(dim=(1, 2))
            & torch.isfinite(self.current_min).all(dim=(1, 2))
            & torch.isfinite(self.current_max).all(dim=(1, 2))
            & torch.isfinite(self.net_speed)
            & torch.isfinite(self.drone_speed)
        )
        observations = observations.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
        return TensorDict(
            {
                "agents": {
                    "observation": observations,
                    "observation_central": observations.flatten(1),
                },
                "stats": self.stats.clone(),
            },
            self.batch_size,
            device=self.device,
        )

    def _update_gate_progress(self):
        contact, invalid, self.fully_behind = gate_transition(
            self.previous_min,
            self.previous_max,
            self.current_min,
            self.current_max,
            self.post_y,
            self.post_radius,
            self.post_height,
        )
        # The base reset performs a commit step for all environments.
        self.contact |= contact & ~self.reset_pending
        self.invalid |= invalid & ~self.reset_pending

    def _shared_observation(self):
        return torch.cat((self.net_center / 4, self.start_xy / 4), dim=-1)

    def _out_of_bounds(self):
        return (
            (self.current_min[..., 2].amin(-1) <= 0.2)
            | (self.current_max[..., 2].amax(-1) > 8)
            | (self.current_min[..., :2].amin(dim=(1, 2)) < -15)
            | (self.current_max[..., :2].amax(dim=(1, 2)) > 15)
        )

    def _lateral_error(self, net_y):
        return net_y

    def _mission_complete(self):
        return self.fully_behind & (self.net_center[:, 0] >= self.cfg.task.finish_x)

    def _compute_reward_and_done(self):
        task = self.cfg.task
        unstable = (
            ~self.finite
            | self._out_of_bounds()
            | (self.attachment_error > task.max_attachment_error)
            | (self.virtual_error > task.max_virtual_edge_error)
            | (self.net_speed > 12)
            | (self.drone_speed > 8)
        )
        failure = self.contact | self.invalid | unstable
        success = self._mission_complete() & ~failure
        terminated = success | failure
        timeout = (self.progress_buf >= self.max_episode_length) & ~terminated
        net_x, net_y = self.net_center[:, :2].unbind(-1)
        progress = (net_x - self.previous_x).nan_to_num(nan=0.0).clamp(-0.1, 0.1)
        self.previous_x = net_x.clone()
        reward = (
            2.5 * progress
            - 0.012 * self._lateral_error(net_y).nan_to_num().clamp(-5, 5).square()
            - 0.025 * self.attachment_error.nan_to_num().clamp(0, 1)
            - 0.006 * self.last_action.square().mean(dim=(1, 2))
            + 12.0 * success
            - 12.0 * failure
        )
        self.stats["return"] += reward.unsqueeze(-1)
        for name, value in (
            ("episode_len", self.progress_buf),
            ("stage_success", success),
            ("failure", failure | timeout),
            ("contact", self.contact),
            ("invalid_crossing", self.invalid & ~self.contact),
            ("unstable", unstable & ~self.contact & ~self.invalid),
            ("timeout", timeout),
            ("attachment_error", self.attachment_error),
            ("net_x", net_x),
        ):
            self.stats[name][:, 0] = value.nan_to_num() if value.is_floating_point() else value
        return TensorDict(
            {
                "agents": {"reward": reward[:, None, None].expand(-1, 4, 1)},
                "stats": self.stats.clone(),
                "done": (terminated | timeout)[:, None],
                "terminated": terminated[:, None],
                "truncated": timeout[:, None],
            },
            self.batch_size,
            device=self.device,
        )
