"""Shared four-carrier net assembly, reset, bounds and observations."""

import omni.usd
import torch
from tensordict import TensorDict
from torchrl.data import BoundedTensorSpec, CompositeSpec, UnboundedContinuousTensorSpec

from omni_drones.envs.isaac_env import AgentSpec, IsaacEnv
from omni_drones.envs.net_capture.tree_utils import NetCaptureTreeCfg, NetCaptureTreeGroup
from omni_drones.robots.drone import MultirotorBase
from omni_drones.utils.torch import quat_axis


class _NetBase(IsaacEnv):
    drone_envelope_radius_m = 0.29

    def __init__(self, cfg, headless):
        self.defer_render = True
        super().__init__(cfg, headless)
        self.group.initialize()
        self.controller = self.controller.to(self.device)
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
        self.net_edges = self.group.visual_edge_indices.reshape(-1, 2)
        if self.group.independent_nodes:
            self.reset_views = (self.group._view,)
            self.node_template = self.group.net_nodes_view.get_world_poses(clone=True)
        else:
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
        self.start_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self.contact = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.reset_pending = torch.zeros_like(self.contact)

    def _spawn_assembly(self, spawn_x=0.0, spawn_y=0.0, spawn_z=3.0):
        task = self.cfg.task
        self.drone, self.controller = MultirotorBase.make(
            task.drone_model.name, task.drone_model.controller
        )
        group_type = NetCaptureTreeGroup
        if task.get('net') == 'msd':
            from .net_msd import MassSpringNet
            group_type = MassSpringNet
        self.group = group_type(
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
        if self.group.independent_nodes:
            self.group.virtual_edge_stiffness = task.msd_stiffness
            self.group.virtual_edge_damping = task.msd_damping
        self.group.spawn(translations=[(spawn_x, spawn_y, spawn_z)])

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

    def _reset_idx(self, env_ids):
        self.group._reset_idx(env_ids)
        starts = self._sample_starts(env_ids)
        self.start_xy[env_ids] = starts
        offset = self._reset_offset(env_ids, starts).unsqueeze(1)
        if self.group.independent_nodes:
            positions, rotations = self.node_template
            nodes = self.group.net_nodes_view
            nodes.set_world_poses(positions[env_ids] + offset, rotations[env_ids], env_ids)
            nodes.set_velocities(positions.new_zeros(len(env_ids), self.group.n_nodes, 6), env_ids)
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
        self.stats[env_ids] = 0.0
        self.reset_pending[env_ids] = True
        self._apply_control()

    def _reset_offset(self, env_ids, starts):
        return torch.nn.functional.pad(starts, (0, 1))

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
        self._update_payload_state()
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
