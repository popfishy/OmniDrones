# MIT License
#
# Copyright (c) 2026 Jiaqi Yang, University of Defense Technology
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


import logging

import omni.usd
import torch
import torch.distributions as D
from torch.func import vmap

import omni_drones.utils.scene as scene_utils

from tensordict.tensordict import TensorDict, TensorDictBase
from torchrl.data import (
    CompositeSpec,
    UnboundedContinuousTensorSpec,
    DiscreteTensorSpec,
)

from omni_drones.envs.isaac_env import AgentSpec, IsaacEnv
from omni_drones.views import XFormPrimView
from omni_drones.utils.torch import (
    cpos,
    off_diag,
    others,
)
from omni_drones.robots.drone import MultirotorBase

from .utils import NetCaptureGroup, NetCaptureCfg


class NetCapture(IsaacEnv):
    r"""
    A cooperative control task where a group of UAVs carry a flexible net
    connected via ropes. The goal for the agents is to collaboratively
    control the net to descend and capture a static target object on the ground.

    ## Observation

    The observation space contains the following items:

    - ``obs_self`` (1, \*): The state of each UAV observed by itself, containing
      its kinematic information with position relative to the net centre.
      It also includes a one-hot vector indicating each drone's identity.
    - ``obs_others`` (k-1, \*): The observed states of other agents.
    - ``obs_net`` (1, \*): Net centre + 4 corner positions relative to the drone.
    - ``obs_target`` (1, \*): Target position relative to the drone.

    ## Reward

    - ``reward_coverage``: Reward for the net covering the target in the XY plane.
    - ``reward_descend``: Reward for the net descending to the target's height.
    - ``reward_capture``: Bonus when the net drapes over the target.
    - ``reward_up``: Reward for keeping drones upright.
    - ``reward_effort``: Penalty for energy consumption.

    ## Config

    | Parameter           | Type  | Default       | Description                          |
    | ------------------- | ----- | ------------- | ------------------------------------ |
    | ``drone_model``     | str   | "hummingbird" |                                      |
    | ``num_drones``      | int   | 4             |                                      |
    | ``net_rows``        | int   | 3             | Number of node rows in the net.      |
    | ``net_cols``        | int   | 3             | Number of node columns in the net.   |
    | ``net_spacing``     | float | 0.5           | Distance between adjacent net nodes. |
    | ``rope_links``      | int   | 12            | Number of segments per rope.         |
    | ``target_size``     | list  | [0.3,0.3,0.3] | Target cube dimensions.              |
    | ``reset_thres``     | float | 2.0           | Net deviation that triggers reset.   |
    | ``capture_thres``   | float | 0.3           | XY distance to count as covering.    |
    | ``safe_distance``   | float | 0.5           | Min separation before penalty.       |
    """

    def __init__(self, cfg, headless):
        self.reward_coverage_weight = cfg.task.reward_coverage_weight
        self.reward_descend_weight = cfg.task.reward_descend_weight
        self.reward_up_weight = cfg.task.reward_up_weight
        self.reward_effort_weight = cfg.task.reward_effort_weight
        self.reward_action_smoothness_weight = cfg.task.reward_action_smoothness_weight
        self.reward_distance_scale = cfg.task.reward_distance_scale
        self.reset_thres = cfg.task.reset_thres
        self.safe_distance = cfg.task.safe_distance
        self.action_scale = cfg.task.get("action_scale", 1.0)
        self.invalid_state_reward = cfg.task.get("invalid_state_reward", -10.0)
        self._bad_state_events = 0

        # Must be set before super().__init__() because _set_specs() uses them
        self.net_rows = cfg.task.net_rows
        self.net_cols = cfg.task.net_cols
        self.n_nodes = self.net_rows * self.net_cols

        super().__init__(cfg, headless)

        self.group.initialize()

        # Target pose (position + orientation) — the object drones must capture.
        # Visual-only markers must stay outside PhysX. Updating a rigid body's USD
        # transform is illegal while the Direct GPU API is enabled.
        self.target = XFormPrimView(
            "/World/envs/.*/target",
            reset_xform_properties=False,
        )
        self.target.initialize()

        # Heading indicator arrow (visual-only)
        self.target_heading_view = XFormPrimView(
            "/World/envs/.*/target_heading",
            reset_xform_properties=False,
        )
        self.target_heading_view.initialize()

        self.init_drone_pos, self.init_drone_rot = self.drone.get_world_poses(clone=True)
        self.init_rotor_pos, self.init_rotor_rot = self.drone.rotors_view.get_world_poses(clone=True)
        self.init_net_nodes_pos, self.init_net_nodes_rot = self.group.net_nodes_view.get_world_poses(clone=True)
        self.init_net_edges_pos, self.init_net_edges_rot = self.group.net_edges_view.get_world_poses(clone=True)
        self.init_rope_segs_pos, self.init_rope_segs_rot = self.group.rope_segs_view.get_world_poses(clone=True)

        # Zero init velocities (matching TransportHover pattern)
        self.init_drone_vels = torch.zeros_like(self.drone.get_velocities())
        self.init_rotor_vels = torch.zeros_like(self.drone.rotors_view.get_velocities())
        self.init_net_nodes_vels = torch.zeros_like(self.group.net_nodes_view.get_velocities())
        self.init_net_edges_vels = torch.zeros_like(self.group.net_edges_view.get_velocities())
        self.init_rope_segs_vels = torch.zeros_like(self.group.rope_segs_view.get_velocities())

        # Random initial position offset for episode variety
        init_offset_cfg = cfg.task.get("init_drone_offset", [1.0, 1.0, 0.5])
        self.init_pos_dist = D.Uniform(
            torch.tensor(init_offset_cfg, device=self.device) * -1,
            torch.tensor(init_offset_cfg, device=self.device),
        )

        # Target: 3D point above the initial net. With the current rope geometry,
        # drone centres start at z≈3.975 (3.0 group + 0.975 above the net).
        self.target_pos_dist = D.Uniform(
            torch.tensor([-1.0, -1.0, 4.5], device=self.device),
            torch.tensor([1.0, 1.0, 5.5], device=self.device),
        )
        self.target_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.target_heading_vec = torch.zeros(self.num_envs, 3, device=self.device)
        self.alpha = 0.8

        # Ensure reset_thres > initial net→target distance so the episode
        # doesn't terminate on frame 0. The net starts at z≈3.0 and the target
        # spawns at z ∈ [4.5, 5.5].
        self.reset_thres = max(self.reset_thres, 10.0)

    def _design_scene(self):
        drone_model_cfg = self.cfg.task.drone_model
        self.drone, self.controller = MultirotorBase.make(
            drone_model_cfg.name, drone_model_cfg.controller
        )
        self.drone.is_articulation = False

        group_cfg = NetCaptureCfg(
            num_drones=self.cfg.task.num_drones,
            net_rows=self.cfg.task.net_rows,
            net_cols=self.cfg.task.net_cols,
            net_spacing=self.cfg.task.net_spacing,
            rope_links=self.cfg.task.rope_links,
            rope_link_length=self.cfg.task.rope_link_length,
            rope_link_radius=self.cfg.task.get("rope_link_radius", 0.02),
            drone_attachment_offset=tuple(
                self.cfg.task.get("drone_attachment_offset", [0.0, 0.0, -0.06])
            ),
            solver_position_iteration_count=self.cfg.task.get(
                "solver_position_iteration_count", 8
            ),
            solver_velocity_iteration_count=self.cfg.task.get(
                "solver_velocity_iteration_count", 2
            ),
        )

        self.group = NetCaptureGroup(drone=self.drone, cfg=group_cfg)

        scene_utils.design_scene()

        self.group.spawn(translations=[(0, 0, 3.0)], enable_collision=True)

        # Visual-only target and heading marker. Do not apply RigidBodyAPI.
        from pxr import UsdGeom, Gf
        target_size = getattr(self.cfg.task, "target_size", [0.3, 0.3, 0.3])

        target = UsdGeom.Cube.Define(
            omni.usd.get_context().get_stage(),
            "/World/envs/env_0/target",
        )
        target.CreateSizeAttr(1.0)
        target.CreateDisplayColorAttr().Set([(0.8, 0.1, 0.1)])
        target.AddTranslateOp().Set(Gf.Vec3f(0, 0, 2.0))
        target.AddOrientOp().Set(Gf.Quatf(1.0))
        target.AddScaleOp().Set(Gf.Vec3f(*target_size))

        arrow = UsdGeom.Capsule.Define(
            omni.usd.get_context().get_stage(),
            "/World/envs/env_0/target_heading",
        )
        arrow.CreateAxisAttr("Z")
        arrow.CreateHeightAttr(0.3)
        arrow.CreateRadiusAttr(0.015)
        arrow.CreateDisplayColorAttr().Set([(0.9, 0.8, 0.1)])
        arrow.AddTranslateOp().Set(Gf.Vec3f(0, 0, 2.0))
        arrow.AddOrientOp().Set(Gf.Quatf(1.0))

        return ["/World/defaultGroundPlane"]

    def _set_specs(self):
        drone_state_dim = self.drone.state_spec.shape[-1] + self.drone.n

        # Net observation per drone (matching TransportHover's payload_state pattern):
        #   drone→net_centre rpos (3) + net_centre vel (3) + net_normal (3) = 9
        net_obs_dim = 9
        # Target observation per drone: position (3D) + heading vector (3D)
        target_obs_dim = 6

        observation_spec = CompositeSpec({
            "obs_self": UnboundedContinuousTensorSpec((1, drone_state_dim)),
            "obs_others": UnboundedContinuousTensorSpec((self.drone.n - 1, 13 + 1)),
            "obs_net": UnboundedContinuousTensorSpec((1, net_obs_dim)),
            "obs_target": UnboundedContinuousTensorSpec((1, target_obs_dim)),
        }).to(self.device)

        # Centralized critic: full state
        observation_central_spec = CompositeSpec({
            "state_drones": UnboundedContinuousTensorSpec((self.drone.n, drone_state_dim)),
            "state_net": UnboundedContinuousTensorSpec((1, net_obs_dim)),
            "state_target": UnboundedContinuousTensorSpec((1, 6)),
        }).to(self.device)

        self.observation_spec = CompositeSpec({
            "agents": {
                "observation": observation_spec.expand(self.drone.n),
                "observation_central": observation_central_spec,
            }
        }).expand(self.num_envs).to(self.device)
        self.action_spec = CompositeSpec({
            "agents": {
                "action": torch.stack([self.drone.action_spec] * self.drone.n, dim=0),
            }
        }).expand(self.num_envs).to(self.device)
        self.reward_spec = CompositeSpec({
            "agents": {
                "reward": UnboundedContinuousTensorSpec((self.drone.n, 1))
            }
        }).expand(self.num_envs).to(self.device)
        self.agent_spec["drone"] = AgentSpec(
            "drone", self.drone.n,
            observation_key=("agents", "observation"),
            action_key=("agents", "action"),
            reward_key=("agents", "reward"),
            state_key=("agents", "state"),
        )

        stats_spec = CompositeSpec({
            "return": UnboundedContinuousTensorSpec(self.drone.n),
            "episode_len": UnboundedContinuousTensorSpec(1),
            "net_target_dist": UnboundedContinuousTensorSpec(1),
            "net_height": UnboundedContinuousTensorSpec(1),
            "uprightness": UnboundedContinuousTensorSpec(1),
            "action_smoothness": UnboundedContinuousTensorSpec(self.drone.n),
        }).expand(self.num_envs).to(self.device)
        self.observation_spec["stats"] = stats_spec
        self.stats = stats_spec.zero()

    def _reset_idx(self, env_ids: torch.Tensor):
        # Sample target position
        target_pos = self.target_pos_dist.sample(env_ids.shape)
        self.target_pos[env_ids] = target_pos

        # NetCaptureGroup owns the drone reset, so invoke it exactly once.
        self.group._reset_idx(env_ids)

        # Random offset for the whole drone-net-rope system.
        # Applied uniformly to ALL bodies so relative positions stay coherent.
        offset = self.init_pos_dist.sample((len(env_ids),))

        # --- Reset all body positions with uniform offset ---
        n_nodes = self.n_nodes
        n_edges = self.init_net_edges_pos.shape[0] // self.num_envs
        n_segs = self.init_rope_segs_pos.shape[0] // self.num_envs

        # Drones + rotors
        d_pos = (self.init_drone_pos[env_ids] + offset.unsqueeze(1)).reshape(-1, 3)
        self.drone.set_world_poses(d_pos, self.init_drone_rot[env_ids].reshape(-1, 4), env_ids)
        self.drone.set_velocities(self.init_drone_vels[env_ids].reshape(-1, 6), env_ids)

        r_pos = (self.init_rotor_pos[env_ids] + offset[:, None, None, :]).reshape(-1, 3)
        self.drone.rotors_view.set_world_poses(r_pos, self.init_rotor_rot[env_ids], env_ids)
        self.drone.rotors_view.set_velocities(self.init_rotor_vels[env_ids].reshape(-1, 6), env_ids)

        # Net nodes + edges
        n_ids = self._flat_env_ids(env_ids, n_nodes)
        net_pos = self.init_net_nodes_pos[n_ids].reshape(len(env_ids), n_nodes, 3)
        net_pos = (net_pos + offset.unsqueeze(1)).reshape(-1, 3)
        net_rot = self.init_net_nodes_rot[n_ids].reshape(-1, 4)
        self.group.net_nodes_view.set_world_poses(net_pos, net_rot, n_ids)
        self.group.net_nodes_view.set_velocities(self.init_net_nodes_vels[n_ids], n_ids)

        e_ids = self._flat_env_ids(env_ids, n_edges)
        edge_pos = self.init_net_edges_pos[e_ids].reshape(len(env_ids), n_edges, 3)
        edge_pos = (edge_pos + offset.unsqueeze(1)).reshape(-1, 3)
        edge_rot = self.init_net_edges_rot[e_ids].reshape(-1, 4)
        self.group.net_edges_view.set_world_poses(edge_pos, edge_rot, e_ids)
        self.group.net_edges_view.set_velocities(self.init_net_edges_vels[e_ids], e_ids)

        # Rope segments
        s_ids = self._flat_env_ids(env_ids, n_segs)
        seg_pos = self.init_rope_segs_pos[s_ids].reshape(len(env_ids), n_segs, 3)
        seg_pos = (seg_pos + offset.unsqueeze(1)).reshape(-1, 3)
        seg_rot = self.init_rope_segs_rot[s_ids].reshape(-1, 4)
        self.group.rope_segs_view.set_world_poses(seg_pos, seg_rot, s_ids)
        self.group.rope_segs_view.set_velocities(self.init_rope_segs_vels[s_ids], s_ids)

        # The simplified task uses a fixed upward capture heading.
        heading_vec = torch.zeros(len(env_ids), 3, device=self.device)
        heading_vec[:, 2] = 1.0
        self.target_heading_vec[env_ids] = heading_vec

        # Target visual markers
        world_pos = target_pos + self.envs_positions[env_ids]
        self.target.set_world_poses(positions=world_pos, indices=env_ids)
        self.target_heading_view.set_world_poses(
            positions=world_pos + heading_vec * 0.15,
            indices=env_ids,
        )

        self.stats[env_ids] = 0.

    def _flat_env_ids(self, env_ids, items_per_env):
        """Expand env_ids to flat per-item indices. E.g., env_ids=[0,2], items=3 → [0,1,2,6,7,8]."""
        return (env_ids.unsqueeze(-1) * items_per_env
                + torch.arange(items_per_env, device=self.device)).reshape(-1)

    def _pre_sim_step(self, tensordict: TensorDictBase):
        actions = tensordict[("agents", "action")]
        self.effort = self.drone.apply_action(actions * self.action_scale)

    def _compute_state_and_obs(self):
        drone_states = self.drone.get_state()

        # Subclasses can provide the same ordered grid state from a different
        # physical representation (for example a GPU particle cloth).
        net_pos_world, net_vel = self._get_net_grid_state()
        effort = getattr(
            self,
            "effort",
            torch.zeros(
                self.num_envs, self.drone.n, device=self.device
            ),
        )
        invalid_state = ~(
            torch.isfinite(drone_states).flatten(1).all(-1)
            & torch.isfinite(net_pos_world).flatten(1).all(-1)
            & torch.isfinite(net_vel).flatten(1).all(-1)
            & torch.isfinite(effort).flatten(1).all(-1)
        )
        unsafe_state = self._get_unsafe_state(
            drone_states, net_pos_world, net_vel
        )
        self._invalid_state = invalid_state.unsqueeze(-1)
        self._unsafe_state = unsafe_state.unsqueeze(-1)
        self._bad_state = self._invalid_state | self._unsafe_state

        if self._bad_state.any():
            count = int(self._bad_state.sum().item())
            self._bad_state_events += count
            if self._bad_state_events <= 10 or self._bad_state_events % 100 == 0:
                logging.warning(
                    "NetCapture safety termination: bad_envs=%s "
                    "(nonfinite=%s, unsafe=%s, reasons=%s, cumulative=%s)",
                    self._bad_state.squeeze(-1).nonzero().squeeze(-1).tolist(),
                    int(self._invalid_state.sum().item()),
                    int(self._unsafe_state.sum().item()),
                    getattr(self, "_unsafe_reason_counts", {}),
                    self._bad_state_events,
                )

        # A terminal transition is still consumed by the critic and GAE. Never
        # expose NaN/Inf or an already-out-of-domain state to the policy; mark it
        # terminated below and provide a finite terminal observation instead.
        # Finite safety violations (for example a stretched soft attachment)
        # are useful terminal observations. Replace values only for actual
        # NaN/Inf states; both cases are still terminated and penalized below.
        bad_drone = self._invalid_state.unsqueeze(-1)
        bad_net = self._invalid_state.unsqueeze(-1)
        self.drone_states = torch.where(
            bad_drone, torch.zeros_like(drone_states), drone_states
        )
        net_pos_world = torch.where(
            bad_net, torch.zeros_like(net_pos_world), net_pos_world
        )
        net_vel = torch.where(bad_net, torch.zeros_like(net_vel), net_vel)
        self.effort = torch.where(
            self._invalid_state, torch.zeros_like(effort), effort
        )
        if self._invalid_state.any():
            bad_envs = self._invalid_state.squeeze(-1)
            self.drone.up[bad_envs] = 0.0
            self.drone.throttle_difference[bad_envs] = 0.0

        net_pos, _ = self.get_env_poses((net_pos_world, None))

        # Reshape to grid for corner-based normal computation
        net_pos_grid = net_pos.reshape(self.num_envs, self.net_rows, self.net_cols, 3)

        # Net centre (mean of all node positions)
        self.net_centre = net_pos.reshape(self.num_envs, -1, 3).mean(dim=1)  # (num_envs, 3)
        self.net_centre_vel = net_vel.reshape(self.num_envs, -1, 3).mean(dim=1)  # (num_envs, 3)

        # Corner positions for net normal computation only
        corner_pos = torch.stack([
            net_pos_grid[:, 0, 0],
            net_pos_grid[:, 0, -1],
            net_pos_grid[:, -1, 0],
            net_pos_grid[:, -1, -1],
        ], dim=1)  # (num_envs, 4, 3)

        # Compute net normal from corner cross product
        v1 = corner_pos[:, 1] - corner_pos[:, 0]  # n02 - n00
        v2 = corner_pos[:, 2] - corner_pos[:, 0]  # n20 - n00
        self.net_normal = torch.nn.functional.normalize(
            torch.cross(v2, v1, dim=-1), dim=-1
        )  # (num_envs, 3)

        # Target position in env frame
        target_pos, _ = self.get_env_poses(self.target.get_world_poses())

        # Relative positions
        drone_pos = self.drone_states[..., :3]  # (num_envs, n, 3)
        net_centre_rpos = self.net_centre.unsqueeze(1) - drone_pos  # drone → net centre
        target_rpos = target_pos.unsqueeze(1) - drone_pos  # drone → target (n, 3)

        # Drone inter-relative positions
        self.drone_rpos = vmap(cpos)(drone_pos, drone_pos)
        self.drone_rpos = vmap(off_diag)(self.drone_rpos)
        self.drone_pdist = torch.norm(self.drone_rpos, dim=-1, keepdim=True)

        # ---- Assemble per-drone observation ----
        obs = TensorDict({}, [self.num_envs, self.drone.n])
        identity = torch.eye(self.drone.n, device=self.device).expand(self.num_envs, -1, -1)
        obs["obs_self"] = torch.cat(
            [net_centre_rpos, self.drone_states[..., 3:], identity], dim=-1
        ).unsqueeze(2)  # (num_envs, n, 1, state_dim)

        obs["obs_others"] = torch.cat(
            [self.drone_rpos, self.drone_pdist, vmap(others)(self.drone_states[..., 3:13])],
            dim=-1,
        )  # (num_envs, n, n-1, ...)

        # Net observation per drone: drone→net_centre rpos + net_centre vel + net_normal
        net_obs_self = torch.cat([
            net_centre_rpos,                                                      # (N, n, 3)
            self.net_centre_vel.unsqueeze(1).expand(-1, self.drone.n, -1),        # (N, n, 3)
            self.net_normal.unsqueeze(1).expand(-1, self.drone.n, -1),            # (N, n, 3)
        ], dim=-1)  # (N, n, 9)

        obs["obs_net"] = net_obs_self.unsqueeze(2)  # (N, n, 1, 9)

        # Target: position (3) + heading vector (3) relative to each drone
        heading_rpos = self.target_heading_vec.unsqueeze(1).expand(-1, self.drone.n, -1)
        obs["obs_target"] = torch.cat([
            target_rpos, heading_rpos,
        ], dim=-1).unsqueeze(2)  # (num_envs, n, 1, 6)

        # ---- Assemble centralized critic observation ----
        state = TensorDict({}, self.num_envs)
        state["state_drones"] = obs["obs_self"].squeeze(2)  # (num_envs, n, state_dim)
        state["state_net"] = torch.cat([
            target_pos - self.net_centre,   # (N, 3): net centre relative to target
            self.net_centre_vel,            # (N, 3)
            self.net_normal,                # (N, 3)
        ], dim=-1).unsqueeze(1)  # (num_envs, 1, 9)
        state["state_target"] = torch.cat([
            target_pos, self.target_heading_vec,
        ], dim=-1).unsqueeze(1)  # (num_envs, 1, 6)

        # ---- Stats ----
        self.net_target_dist = torch.norm(
            self.net_centre - target_pos, dim=-1, keepdim=True
        )

        self.stats["net_target_dist"].lerp_(self.net_target_dist, (1 - self.alpha))
        self.stats["net_height"].lerp_(self.net_centre[..., 2:3], (1 - self.alpha))
        self.stats["uprightness"].lerp_(
            self.drone.up[..., 2].mean(-1, keepdim=True), (1 - self.alpha)
        )
        self.stats["action_smoothness"].lerp_(-self.drone.throttle_difference, (1 - self.alpha))

        return TensorDict(
            {
                "agents": {
                    "observation": obs,
                    "observation_central": state,
                },
                "stats": self.stats.clone(),
            },
            self.num_envs,
        )

    def _compute_reward_and_done(self):
        """
        Reward function (shared across all K drones):

        Let:
          p_net  ∈ ℝ³ : net centre position
          n_net  ∈ ℝ³ : net normal (unit vector)
          p_tgt  ∈ ℝ³ : target position
          v_tgt  ∈ ℝ³ : target heading (unit, upward)
          p_i    ∈ ℝ³ : drone i position
          u_i    ∈ ℝ³ : drone i up vector (unit)

        1.  r_pos = exp(-β · ‖p_tgt - p_net‖)              position: exponential decay with distance
        2.  r_head = ((n_net · v_tgt + 1) / 2)²            heading: alignment of net normal → target direction
        3.  r_phead = r_pos · r_head                       coupled: heading only matters when close
        4.  r_up = mean_i[ ((u_i · e_z + 1) / 2)² ]       upright: drones stay level
        5.  r_eff = -(w_eff / K) Σ_i throttle_i            effort: energy penalty
        6.  r_sep = min(1, min_{i≠j} ‖p_i-p_j‖ / d_safe)²  separation: anti-collision factor
        7.  r_smooth = -(w_smooth / K) Σ_i ‖Δ throttle_i‖  smoothness: abrupt-change penalty

        Total (per timestep, same for all drones):
          r = r_sep · ( w_pos·r_pos + w_head·r_phead + w_up·r_up + r_eff + r_smooth )
        """
        target_pos, _ = self.get_env_poses(self.target.get_world_poses())

        N, K = self.num_envs, self.drone.n

        # --- 1. Position ---
        dist = torch.norm(self.net_centre - target_pos, dim=-1, keepdim=True)  # (N, 1)
        self.net_target_dist = dist
        r_pos = torch.exp(-dist * self.reward_distance_scale)

        # --- 2. Heading alignment ---
        alignment = (self.net_normal * self.target_heading_vec).sum(dim=-1, keepdim=True)  # [-1, 1]
        r_head = torch.square((alignment + 1) / 2)   # [0, 1], 1 = perfect alignment
        r_phead = r_pos * r_head                      # coupled

        # --- 3. Upright ---
        r_up = torch.square((self.drone.up[..., 2] + 1) / 2).mean(-1, keepdim=True)  # (N, 1)

        # --- 4. Effort ---
        r_eff = -self.reward_effort_weight * self.effort.mean(-1, keepdim=True)  # (N, 1)

        # --- 5. Separation (multiplicative like TransportTrack) ---
        sep = self.drone_pdist.min(dim=-2).values.min(dim=-2).values  # (N, 1)
        r_sep = torch.square((sep / self.safe_distance).clamp(0, 1))

        # --- 6. Action smoothness ---
        r_smooth = -self.reward_action_smoothness_weight * \
            self.drone.throttle_difference.mean(-1, keepdim=True)  # (N, 1)

        # --- Total ---
        r_total = (
            self.reward_coverage_weight * r_pos
            + self.reward_descend_weight * r_phead
            + self.reward_up_weight * r_up
            + r_eff
            + r_smooth
        ) * r_sep

        reward = torch.zeros(N, K, 1, device=self.device)
        reward[:] = r_total.reshape(N, 1, 1)

        # --- Termination ---
        misbehave = (
            (self.drone_states[..., 2] < 0.2).any(-1, keepdim=True)
            | (dist > self.reset_thres)
        )
        terminated = misbehave | self._bad_state
        truncated = (self.progress_buf >= self.max_episode_length).unsqueeze(-1)

        # Invalid physics is an environment failure, not a learning target.
        # Use a finite penalty so GAE/value normalization cannot be poisoned.
        reward = torch.where(
            self._bad_state.unsqueeze(-1),
            torch.full_like(reward, self.invalid_state_reward),
            reward,
        )

        # --- Stats ---
        self.stats["return"].add_(reward.mean(1))
        self.stats["episode_len"][:] = self.progress_buf.unsqueeze(-1)

        return TensorDict(
            {
                "agents": {"reward": reward},
                "done": terminated | truncated,
                "terminated": terminated,
                "truncated": truncated,
            },
            self.batch_size,
        )

    def _get_unsafe_state(
        self,
        drone_states: torch.Tensor,
        net_pos_world: torch.Tensor,
        net_vel: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-environment finite-but-out-of-domain physics state."""
        return torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

    def _get_net_grid_state(self):
        """Return ordered net point positions and linear velocities in world frame.

        The rigid NetCapture implementation stores one RigidBody per point.  A
        cloth-backed implementation overrides this hook while preserving the
        observation/reward interface above.
        """
        net_pos_world, _ = self.group.net_nodes_view.get_world_poses()
        net_vel_world = self.group.net_nodes_view.get_velocities()
        net_pos_world = net_pos_world.reshape(self.num_envs, self.n_nodes, 3)
        net_vel_world = net_vel_world.reshape(self.num_envs, self.n_nodes, 6)[..., :3]
        return net_pos_world, net_vel_world
