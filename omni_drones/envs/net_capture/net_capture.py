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

from .flight_reward import (
    compute_flight_reward_terms,
    curriculum_stage_from_frames,
)
from .capture import (
    CAPTURED,
    CAPTURED_VARIANT,
    DROPPED,
    MISSED,
    NEAR_VARIANT,
    NUM_CAPTURE_PHASES,
    PRIMARY_VARIANT,
    RELEASED,
    SUPPORTED,
    capture_geometry,
    capture_failures_enabled,
    capture_transition_masks,
    compute_capture_phase_reward_terms,
    compute_guidance_velocity,
    compute_guided_reward_terms,
    episode_variant_from_uniform,
    loaded_equilibrium_gap,
    phase_one_hot,
)
from .utils import NetCaptureGroup, NetCaptureCfg


class NetCapture(IsaacEnv):
    r"""
    A cooperative control task where a group of UAVs carry a flexible net
    connected via ropes. The goal for the agents is to collaboratively
    control the net toward a staged three-dimensional capture target.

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
        self._configure_task(cfg)

        # Must be set before super().__init__() because _set_specs() uses them.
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
        self.init_net_centre = (
            self.init_net_nodes_pos.reshape(self.num_envs, self.n_nodes, 3).mean(1)
            - self.envs_positions
        )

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

        # Legacy absolute target distribution. The flight curriculum samples a
        # controlled offset from the reset net centre instead.
        self.target_pos_dist = D.Uniform(
            torch.tensor([-1.0, -1.0, 4.5], device=self.device),
            torch.tensor([1.0, 1.0, 5.5], device=self.device),
        )
        self.target_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.target_heading_vec = torch.zeros(self.num_envs, 3, device=self.device)
        self.alpha = 0.8
        self._initialize_task_runtime()

        # The full aerial-capture target may be more than the legacy reset
        # threshold from the initial net centre.
        if self.curriculum_enabled or self.reward_mode == "legacy":
            self.reset_thres = max(self.reset_thres, 10.0)

    def _configure_task(self, cfg):
        """Read shared reward, observation and curriculum configuration."""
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
        self.reward_mode = cfg.task.get("reward_mode", "legacy")
        self.reward_distance_weight = cfg.task.get("reward_distance_weight", 1.0)
        self.reward_progress_weight = cfg.task.get("reward_progress_weight", 8.0)
        self.reward_progress_clip = cfg.task.get("reward_progress_clip", 0.05)
        self.reward_heading_weight = cfg.task.get("reward_heading_weight", 0.2)
        self.reward_survival_weight = cfg.task.get("reward_survival_weight", 0.1)
        self.reward_separation_weight = cfg.task.get("reward_separation_weight", 0.25)
        self.hover_effort = cfg.task.get("hover_effort", 2.6)
        self.failure_reward = cfg.task.get("failure_reward", -20.0)
        self.success_bonus = cfg.task.get("success_bonus", 10.0)
        self.success_distance = cfg.task.get("success_distance", 0.25)
        self.success_speed = cfg.task.get("success_speed", 0.5)
        self.success_alignment = cfg.task.get("success_alignment", 0.8)
        self.success_hold_steps = int(cfg.task.get("success_hold_steps", 30))
        self.observe_connection_errors = cfg.task.get(
            "observe_connection_errors", False
        )
        self.control_mode = cfg.task.get("control_mode", "rotor")
        self.max_command_velocity = cfg.task.get(
            "max_command_velocity", [1.0, 1.0, 1.0]
        )
        self.max_command_yaw_rate = float(
            cfg.task.get("max_command_yaw_rate", 1.0)
        )
        self.command_position_min = cfg.task.get(
            "command_position_min", [-4.0, -4.0, 0.5]
        )
        self.command_position_max = cfg.task.get(
            "command_position_max", [4.0, 4.0, 8.0]
        )
        self.max_command_acceleration = cfg.task.get(
            "max_command_acceleration", [1000.0, 1000.0, 1000.0]
        )
        if self.control_mode not in ("rotor", "lee_velocity"):
            raise ValueError(f"Unknown NetCapture control_mode: {self.control_mode}")

        guidance = cfg.task.get("guidance", {})
        self.guidance_enabled = bool(guidance.get("enabled", True))
        self.residual_velocity_scale = guidance.get(
            "residual_velocity_scale", [0.5, 0.5, 0.3]
        )
        self.residual_yaw_rate_scale = float(
            guidance.get("residual_yaw_rate_scale", 0.2)
        )
        self.formation_position_gain = float(
            guidance.get("formation_position_gain", 0.8)
        )
        self.formation_velocity_gain = float(
            guidance.get("formation_velocity_gain", 0.3)
        )
        self.guidance_vertical_speed = float(
            guidance.get("vertical_speed", 0.6)
        )
        self.guidance_vertical_gain = float(
            guidance.get("vertical_gain", 1.0)
        )
        self.guidance_vertical_damping = float(
            guidance.get("vertical_damping", 0.5)
        )
        self.guidance_near_position_gain = float(
            guidance.get("near_position_gain", 1.0)
        )
        self.guidance_near_velocity_gain = float(
            guidance.get("near_velocity_gain", 0.5)
        )
        self.guidance_release_planar_gain = float(
            guidance.get("release_planar_gain", 1.0)
        )
        self.guidance_release_damping = float(
            guidance.get("release_damping", 0.5)
        )
        self.guidance_scoop_speed = float(guidance.get("scoop_speed", 0.225))

        load_compensation = cfg.task.get("load_compensation", {})
        self.equilibrium_settle_steps = int(
            load_compensation.get("settle_steps", 120)
        )
        gravity = cfg.task.get("sim", {}).get("gravity", [0.0, 0.0, -9.81])
        self.gravity_magnitude = abs(float(gravity[2]))
        tree = cfg.task.get("tree", {})
        node_mass = float(tree.get("node_mass", 0.01))
        corner_mass = float(tree.get("corner_mass", node_mass))
        rope_link_mass = float(cfg.task.get("rope_link_mass", 0.01))
        node_count = int(cfg.task.net_rows) * int(cfg.task.net_cols)
        self.empty_suspended_mass = (
            max(node_count - 4, 0) * node_mass
            + min(node_count, 4) * corner_mass
            + int(cfg.task.num_drones)
            * int(cfg.task.rope_links)
            * rope_link_mass
        )

        capture = cfg.task.get("capture", {})
        self.target_mass = float(capture.get("target_mass", 0.05))
        self.capture_standoff = float(capture.get("standoff", 0.40))
        self.capture_rest_offset = float(capture.get("rest_offset", 0.15))
        self.capture_entry_drop_distance = float(
            capture.get("entry_drop_distance", 0.02)
        )
        self.capture_ready_gap_tolerance = float(
            capture.get("ready_gap_tolerance", 0.05)
        )
        self.capture_planar_radius = float(capture.get("planar_radius", 0.35))
        self.capture_drop_radius = float(capture.get("drop_radius", 0.55))
        self.capture_impact_speed_limit = float(
            capture.get("impact_speed_limit", 0.75)
        )
        self.capture_relative_speed_limit = float(
            capture.get("hold_relative_speed", 0.20)
        )
        self.capture_release_hold_steps = int(
            capture.get("release_hold_steps", 32)
        )
        self.capture_hold_steps = int(capture.get("hold_steps", 125))
        self.capture_event_bonus = float(capture.get("event_bonus", 10.0))
        self.capture_success_bonus = float(capture.get("success_bonus", 30.0))
        self.capture_time_penalty = float(capture.get("time_penalty", 0.01))
        self.capture_proxy_stiffness = float(capture.get("proxy_stiffness", 8.0))
        self.cruise_speed = float(capture.get("cruise_speed", 2.0))
        self.brake_distance = float(capture.get("brake_distance", 3.0))
        self.near_distance = float(capture.get("near_distance", 0.5))
        self.near_speed = float(capture.get("near_speed", 0.2))
        self.loaded_equilibrium_gap = loaded_equilibrium_gap(
            target_mass=self.target_mass,
            gravity=float(gravity[2]),
            rest_offset=self.capture_rest_offset,
            stiffness=self.capture_proxy_stiffness,
        )

        guided_reward = cfg.task.get("guided_reward", {})
        self.guided_velocity_weight = float(
            guided_reward.get("velocity_weight", 0.5)
        )
        self.guided_formation_weight = float(
            guided_reward.get("formation_weight", 0.5)
        )
        self.guided_tilt_weight = float(guided_reward.get("tilt_weight", 0.5))
        self.guided_connection_weight = float(
            guided_reward.get("connection_weight", 0.1)
        )
        self.guided_attachment_error_scale = float(
            guided_reward.get("attachment_error_scale", 0.1)
        )
        self.guided_virtual_edge_error_scale = float(
            guided_reward.get("virtual_edge_error_scale", 0.15)
        )
        self.guided_residual_weight = float(
            guided_reward.get("residual_weight", 0.02)
        )
        self.guided_phase_planar_weight = float(
            guided_reward.get("phase_planar_weight", 2.0)
        )
        self.guided_phase_gap_weight = float(
            guided_reward.get("phase_gap_weight", 2.0)
        )
        self.guided_phase_relative_speed_weight = float(
            guided_reward.get("phase_relative_speed_weight", 1.0)
        )

        curriculum = cfg.task.get("curriculum", {})
        self.curriculum_enabled = bool(curriculum.get("enabled", False))
        self.curriculum_manual_stage = int(curriculum.get("manual_stage", -1))
        self.curriculum_stages = list(curriculum.get("stages", []))
        self.initial_net_height = float(curriculum.get("initial_net_height", 3.0))
        promotion = curriculum.get("promotion", {})
        self.curriculum_promotion_mode = str(
            promotion.get("mode", "fixed_frames")
        )
        self._performance_curriculum_stage = 0
        if self.curriculum_enabled and not self.curriculum_stages:
            raise ValueError("NetCapture curriculum.enabled requires at least one stage")

    def _initialize_task_runtime(self):
        self.curriculum_frames = 0
        self.previous_net_target_dist = torch.full(
            (self.num_envs, 1), float("nan"), device=self.device
        )
        self.success_counter = torch.zeros(
            self.num_envs, 1, dtype=torch.long, device=self.device
        )
        self.last_actions = torch.zeros(
            self.num_envs,
            self.drone.n,
            self.drone.action_spec.shape[-1],
            device=self.device,
        )
        self.last_rotor_commands = torch.zeros_like(self.last_actions)
        self.action_change = torch.zeros(
            self.num_envs, 1, device=self.device
        )
        self.command_pos = torch.zeros(
            self.num_envs, self.drone.n, 3, device=self.device
        )
        self.command_origin = torch.zeros_like(self.command_pos)
        self.command_velocity = torch.zeros_like(self.command_pos)
        self.command_yaw = torch.zeros(
            self.num_envs, self.drone.n, 1, device=self.device
        )
        self.formation_reference = torch.zeros_like(self.command_pos)
        self.formation_error = torch.zeros_like(self.command_pos)
        self.guidance_velocity = torch.zeros(
            self.num_envs, 3, device=self.device
        )
        self.residual_velocity = torch.zeros_like(self.command_pos)
        self.episode_variant = torch.full(
            (self.num_envs,),
            PRIMARY_VARIANT,
            dtype=torch.long,
            device=self.device,
        )
        self.capture_phase = torch.full(
            (self.num_envs,), SUPPORTED, dtype=torch.long, device=self.device
        )
        self.capture_ready_counter = torch.zeros(
            self.num_envs, 1, dtype=torch.long, device=self.device
        )
        self.capture_hold_counter = torch.zeros_like(self.capture_ready_counter)
        self.episode_preloaded = torch.zeros(
            self.num_envs, 1, dtype=torch.bool, device=self.device
        )
        self.initial_horizontal_distance = torch.zeros(
            self.num_envs, 1, device=self.device
        )
        self.hover_reference = torch.zeros(
            self.num_envs, 3, device=self.device
        )
        self.previous_normal_gap = torch.full(
            (self.num_envs, 1), float("nan"), device=self.device
        )
        self.episode_capture_entry_gap = torch.full(
            (self.num_envs, 1), self.capture_standoff, device=self.device
        )
        self.capture_event = torch.zeros(
            self.num_envs, 1, dtype=torch.bool, device=self.device
        )
        self.miss_event = torch.zeros_like(self.capture_event)
        self.drop_event = torch.zeros_like(self.capture_event)
        self.capture_impact_speed = torch.zeros(
            self.num_envs, 1, device=self.device
        )
        self.time_to_staging = torch.full(
            (self.num_envs, 1), self.max_episode_length * self.dt,
            device=self.device,
        )
        self.cruise_speed_sum = torch.zeros(
            self.num_envs, 1, device=self.device
        )
        self.cruise_alignment_sum = torch.zeros_like(self.cruise_speed_sum)
        self.cruise_samples = torch.zeros_like(self.cruise_speed_sum)
        self.near_entry_speed = torch.full(
            (self.num_envs, 1),
            float(self.max_command_velocity[0]),
            device=self.device,
        )
        self.near_entry_recorded = torch.zeros_like(self.capture_event)
        self.attachment_error_current = torch.zeros(
            self.num_envs, 1, device=self.device
        )
        self.virtual_edge_error_current = torch.zeros_like(
            self.attachment_error_current
        )
        if self.control_mode == "lee_velocity":
            if self.controller is None:
                raise ValueError(
                    "control_mode=lee_velocity requires a configured controller"
                )
            self.controller = self.controller.to(self.device)

    def set_curriculum_frames(self, frames: int):
        """Synchronize the curriculum with absolute collector frames."""
        old_stage = self.curriculum_stage
        self.curriculum_frames = max(0, int(frames))
        new_stage = self.curriculum_stage
        if new_stage != old_stage:
            stage_cfg = self._current_curriculum_config()
            logging.info(
                "NetCapture curriculum advanced: stage=%s name=%s frames=%s",
                new_stage,
                stage_cfg.get("name", f"stage_{new_stage}"),
                self.curriculum_frames,
            )

    def set_curriculum_stage(self, stage: int):
        """Select the active performance-gated stage without rebuilding physics."""
        if not self.curriculum_stages:
            return
        stage = max(0, min(int(stage), len(self.curriculum_stages) - 1))
        old_stage = self.curriculum_stage
        self._performance_curriculum_stage = stage
        if stage != old_stage:
            logging.info(
                "NetCapture performance curriculum selected: stage=%s name=%s",
                stage,
                self.curriculum_stages[stage].get("name", f"stage_{stage}"),
            )

    @property
    def curriculum_stage(self) -> int:
        if not self.curriculum_enabled:
            return 0
        if self.curriculum_manual_stage >= 0:
            return min(
                self.curriculum_manual_stage, len(self.curriculum_stages) - 1
            )
        if self.curriculum_promotion_mode == "performance":
            return self._performance_curriculum_stage
        return curriculum_stage_from_frames(
            self.curriculum_stages,
            self.curriculum_frames,
            self.curriculum_manual_stage,
        )

    def _current_curriculum_config(self):
        if not self.curriculum_enabled:
            return None
        return self.curriculum_stages[self.curriculum_stage]

    def _sample_episode_variants(self, env_ids):
        """Choose the primary, near, or already-captured episode mixture."""
        stage = self._current_curriculum_config() or {}
        if not self.training:
            variants = torch.full(
                (len(env_ids),),
                PRIMARY_VARIANT,
                dtype=torch.long,
                device=self.device,
            )
        else:
            variants = episode_variant_from_uniform(
                torch.rand(len(env_ids), device=self.device),
                near_probability=float(stage.get("near_mix_probability", 0.0)),
                captured_probability=float(
                    stage.get("captured_mix_probability", 0.0)
                ),
            )
        self.episode_variant[env_ids] = variants

    def _sample_target_positions(self, env_ids, initial_net_centre):
        """Sample env-local targets relative to the settled net centre."""
        stage = self._current_curriculum_config()
        if stage is None:
            return self.target_pos_dist.sample(env_ids.shape)

        if "horizontal_distance_min" in stage:
            radius_min = float(stage.get("horizontal_distance_min", 0.0))
            radius_max = float(stage.get("horizontal_distance_max", radius_min))
            height_min = float(stage.get("height_offset_min", 0.0))
            height_max = float(stage.get("height_offset_max", height_min))
            radius = radius_min + torch.rand(
                len(env_ids), device=self.device
            ) * (radius_max - radius_min)
            angle = torch.rand(len(env_ids), device=self.device) * 2.0 * torch.pi
            height = height_min + torch.rand(
                len(env_ids), device=self.device
            ) * (height_max - height_min)
            relative = torch.stack(
                [radius * torch.cos(angle), radius * torch.sin(angle), height],
                dim=-1,
            )
        else:
            low = torch.as_tensor(
                stage.get("target_offset_min"),
                dtype=torch.float32,
                device=self.device,
            )
            high = torch.as_tensor(
                stage.get("target_offset_max"),
                dtype=torch.float32,
                device=self.device,
            )
            relative = low + torch.rand(
                len(env_ids), 3, device=self.device
            ) * (high - low)

        near = self.episode_variant[env_ids] == NEAR_VARIANT
        if near.any():
            radius_min = float(stage.get("mix_near_horizontal_distance_min", 0.5))
            radius_max = float(stage.get("mix_near_horizontal_distance_max", 2.0))
            height_min = float(stage.get("mix_near_height_offset_min", 0.8))
            height_max = float(stage.get("mix_near_height_offset_max", 1.5))
            count = int(near.sum().item())
            radius = radius_min + torch.rand(count, device=self.device) * (
                radius_max - radius_min
            )
            angle = torch.rand(count, device=self.device) * 2.0 * torch.pi
            height = height_min + torch.rand(count, device=self.device) * (
                height_max - height_min
            )
            relative[near] = torch.stack(
                [radius * torch.cos(angle), radius * torch.sin(angle), height],
                dim=-1,
            )
        return initial_net_centre + relative

    def _initial_net_centre_for_reset(self, env_ids, offset):
        if hasattr(self, "init_net_centre"):
            return self.init_net_centre[env_ids] + offset
        fallback = offset.clone()
        fallback[:, 2] += self.initial_net_height
        return fallback

    def _stage_mode(self) -> str:
        stage = self._current_curriculum_config()
        return str(stage.get("task_mode", "capture")) if stage else "capture"

    def _episode_step_limit(self) -> int:
        stage = self._current_curriculum_config() or {}
        return max(
            1,
            min(
                int(stage.get("episode_steps", self.max_episode_length)),
                int(self.max_episode_length),
            ),
        )

    @property
    def evaluation_steps(self) -> int:
        stage = self._current_curriculum_config() or {}
        return max(
            1,
            min(
                int(stage.get("evaluation_steps", self._episode_step_limit())),
                int(self.max_episode_length),
            ),
        )

    def _reset_capture_runtime(self, env_ids, target_pos, initial_net_centre):
        """Reset per-episode capture state and return the actual target pose."""
        self.hover_reference[env_ids] = initial_net_centre
        self.initial_horizontal_distance[env_ids] = torch.linalg.vector_norm(
            (target_pos - initial_net_centre)[:, :2], dim=-1, keepdim=True
        )
        self.capture_phase[env_ids] = SUPPORTED
        self.capture_ready_counter[env_ids] = 0
        self.capture_hold_counter[env_ids] = 0
        self.capture_event[env_ids] = False
        self.miss_event[env_ids] = False
        self.drop_event[env_ids] = False
        self.capture_impact_speed[env_ids] = 0.0
        self.previous_normal_gap[env_ids] = float("nan")
        self.episode_capture_entry_gap[env_ids] = self.capture_standoff
        self.time_to_staging[env_ids] = self._episode_step_limit() * self.dt
        self.cruise_speed_sum[env_ids] = 0.0
        self.cruise_alignment_sum[env_ids] = 0.0
        self.cruise_samples[env_ids] = 0.0
        self.near_entry_speed[env_ids] = float(self.max_command_velocity[0])
        self.near_entry_recorded[env_ids] = False

        preloaded = (
            self.episode_variant[env_ids] == CAPTURED_VARIANT
        ).unsqueeze(-1)
        self.episode_preloaded[env_ids] = preloaded
        if preloaded.any():
            local_indices = preloaded.squeeze(-1)
            target_pos = target_pos.clone()
            target_pos[local_indices] = initial_net_centre[local_indices]
            target_pos[local_indices, 2] += self.loaded_equilibrium_gap
            self.capture_phase[env_ids[local_indices]] = CAPTURED
        return target_pos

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
            rope_link_mass=self.cfg.task.get("rope_link_mass", 0.01),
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
        capture_reward = self.reward_mode in ("capture_v1", "capture_v2")

        # Net observation per drone (matching TransportHover's payload_state pattern):
        #   drone→net_centre rpos (3) + net_centre vel (3) + net_normal (3) = 9
        net_obs_dim = 9
        # Capture objectives add target velocity and the five-state phase.
        # capture_v2 also adds explicit task-guidance observations below.
        target_obs_dim = (
            6 + NUM_CAPTURE_PHASES
            if capture_reward
            else 6
        )

        observation_spec = CompositeSpec({
            "obs_self": UnboundedContinuousTensorSpec((1, drone_state_dim)),
            "obs_others": UnboundedContinuousTensorSpec((self.drone.n - 1, 13 + 1)),
            "obs_net": UnboundedContinuousTensorSpec((1, net_obs_dim)),
            "obs_target": UnboundedContinuousTensorSpec((1, target_obs_dim)),
        }).to(self.device)
        if capture_reward:
            # Pre-capture error, deterministic velocity prior, per-UAV
            # formation error, release readiness, and stable-load progress.
            observation_spec["obs_guidance"] = UnboundedContinuousTensorSpec(
                (1, 11), device=self.device
            )
        if self.observe_connection_errors:
            # Per tether: endpoint residual vector (3), residual norm (1), and
            # the maximum loop-closure error of the flexible net (1).
            observation_spec["obs_connection"] = UnboundedContinuousTensorSpec(
                (1, 5), device=self.device
            )
        if self.control_mode == "lee_velocity":
            observation_spec["obs_command"] = UnboundedContinuousTensorSpec(
                (1, 7 if capture_reward else 4),
                device=self.device,
            )

        # Centralized critic: full state
        observation_central_spec = CompositeSpec({
            "state_drones": UnboundedContinuousTensorSpec((self.drone.n, drone_state_dim)),
            "state_net": UnboundedContinuousTensorSpec((1, net_obs_dim)),
            "state_target": UnboundedContinuousTensorSpec((1, target_obs_dim)),
        }).to(self.device)
        if capture_reward:
            observation_central_spec["state_guidance"] = (
                UnboundedContinuousTensorSpec(
                    (self.drone.n, 11), device=self.device
                )
            )
        if self.observe_connection_errors:
            observation_central_spec["state_connection"] = (
                UnboundedContinuousTensorSpec(
                    (self.drone.n, 5), device=self.device
                )
            )
        if self.control_mode == "lee_velocity":
            observation_central_spec["state_command"] = (
                UnboundedContinuousTensorSpec(
                    (
                        self.drone.n,
                        7 if capture_reward else 4,
                    ),
                    device=self.device,
                )
            )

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
            "action_mean": UnboundedContinuousTensorSpec(1),
            "action_saturation": UnboundedContinuousTensorSpec(1),
            "rotor_command_mean": UnboundedContinuousTensorSpec(1),
            "rotor_command_saturation": UnboundedContinuousTensorSpec(1),
            "throttle_mean": UnboundedContinuousTensorSpec(1),
            "effort_mean": UnboundedContinuousTensorSpec(1),
            "attachment_error": UnboundedContinuousTensorSpec(1),
            "virtual_edge_error": UnboundedContinuousTensorSpec(1),
            "reward_distance": UnboundedContinuousTensorSpec(1),
            "reward_progress": UnboundedContinuousTensorSpec(1),
            "reward_survival": UnboundedContinuousTensorSpec(1),
            "reward_effort": UnboundedContinuousTensorSpec(1),
            "reward_separation": UnboundedContinuousTensorSpec(1),
            "success": UnboundedContinuousTensorSpec(1),
            "failure": UnboundedContinuousTensorSpec(1),
            "safety_failure": UnboundedContinuousTensorSpec(1),
            "curriculum_stage": UnboundedContinuousTensorSpec(1),
            "stage_success": UnboundedContinuousTensorSpec(1),
            "empty_episode": UnboundedContinuousTensorSpec(1),
            "loaded_episode": UnboundedContinuousTensorSpec(1),
            "empty_success": UnboundedContinuousTensorSpec(1),
            "loaded_success": UnboundedContinuousTensorSpec(1),
            "capture_phase": UnboundedContinuousTensorSpec(1),
            "capture_success": UnboundedContinuousTensorSpec(1),
            "capture_event": UnboundedContinuousTensorSpec(1),
            "miss_failure": UnboundedContinuousTensorSpec(1),
            "drop_failure": UnboundedContinuousTensorSpec(1),
            "far_episode": UnboundedContinuousTensorSpec(1),
            "far_success": UnboundedContinuousTensorSpec(1),
            "staging_error": UnboundedContinuousTensorSpec(1),
            "planar_error": UnboundedContinuousTensorSpec(1),
            "normal_gap": UnboundedContinuousTensorSpec(1),
            "net_speed": UnboundedContinuousTensorSpec(1),
            "hover_error": UnboundedContinuousTensorSpec(1),
            "net_uprightness": UnboundedContinuousTensorSpec(1),
            "target_relative_speed": UnboundedContinuousTensorSpec(1),
            "capture_impact_speed": UnboundedContinuousTensorSpec(1),
            "cruise_speed": UnboundedContinuousTensorSpec(1),
            "cruise_alignment": UnboundedContinuousTensorSpec(1),
            "near_speed": UnboundedContinuousTensorSpec(1),
            "time_to_staging": UnboundedContinuousTensorSpec(1),
            "reward_velocity": UnboundedContinuousTensorSpec(1),
            "reward_capture": UnboundedContinuousTensorSpec(1),
            "reward_stability": UnboundedContinuousTensorSpec(1),
            "stability_progress": UnboundedContinuousTensorSpec(1),
            "release_progress": UnboundedContinuousTensorSpec(1),
            "capture_hold_progress": UnboundedContinuousTensorSpec(1),
            "preloaded_probability": UnboundedContinuousTensorSpec(1),
        }).expand(self.num_envs).to(self.device)
        self.observation_spec["stats"] = stats_spec
        self.stats = stats_spec.zero()

    def _reset_idx(self, env_ids: torch.Tensor):
        # NetCaptureGroup owns the drone reset, so invoke it exactly once.
        self.group._reset_idx(env_ids)

        # Random offset for the whole drone-net-rope system.
        # Applied uniformly to ALL bodies so relative positions stay coherent.
        offset = self.init_pos_dist.sample((len(env_ids),))
        initial_net_centre = self._initial_net_centre_for_reset(env_ids, offset)
        self._sample_episode_variants(env_ids)
        target_pos = self._sample_target_positions(env_ids, initial_net_centre)
        target_pos = self._reset_capture_runtime(
            env_ids, target_pos, initial_net_centre
        )
        self.target_pos[env_ids] = target_pos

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
        self.previous_net_target_dist[env_ids] = float("nan")
        self.success_counter[env_ids] = 0
        drone_world_pos = (
            self.init_drone_pos[env_ids] + offset.unsqueeze(1)
        )
        self.command_pos[env_ids] = (
            drone_world_pos - self.envs_positions[env_ids].unsqueeze(1)
        )
        self.command_origin[env_ids] = self.command_pos[env_ids]
        self.command_velocity[env_ids] = 0.0
        self.command_yaw[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_rotor_commands[env_ids] = 0.0
        self.action_change[env_ids] = 0.0
        self.formation_reference[env_ids] = (
            self.command_pos[env_ids] - initial_net_centre.unsqueeze(1)
        )
        self.formation_error[env_ids] = 0.0
        self.guidance_velocity[env_ids] = 0.0
        self.residual_velocity[env_ids] = 0.0

    def _flat_env_ids(self, env_ids, items_per_env):
        """Expand env_ids to flat per-item indices. E.g., env_ids=[0,2], items=3 → [0,1,2,6,7,8]."""
        return (env_ids.unsqueeze(-1) * items_per_env
                + torch.arange(items_per_env, device=self.device)).reshape(-1)

    def _load_feedforward_acceleration(self):
        """Return per-UAV acceleration that supports the known suspended mass."""
        target_acc = torch.zeros_like(self.command_pos)
        controller_mass = getattr(self.controller, "mass", None)
        if controller_mass is None:
            drone_mass = torch.as_tensor(
                self.drone.MASS_0, device=self.device, dtype=target_acc.dtype
            ).reshape(-1)[0]
        else:
            drone_mass = controller_mass.to(
                device=self.device, dtype=target_acc.dtype
            ).reshape(-1)[0]
        carried_target_mass = (
            (self.capture_phase == CAPTURED).to(target_acc.dtype)
            * self.target_mass
        )
        per_drone_mass = (
            self.empty_suspended_mass + carried_target_mass
        ) / float(self.drone.n)
        target_acc[..., 2] = (
            self.gravity_magnitude
            * per_drone_mass.unsqueeze(-1)
            / drone_mass.clamp_min(1.0e-6)
        )
        return target_acc

    def _pre_sim_step(self, tensordict: TensorDictBase):
        actions = tensordict[("agents", "action")]
        self.action_change.copy_(
            torch.mean(
                torch.square(actions - self.last_actions),
                dim=(-1, -2),
            ).unsqueeze(-1)
        )
        self.last_actions.copy_(actions)
        if self.control_mode == "lee_velocity":
            velocity_limit = torch.as_tensor(
                self.max_command_velocity,
                dtype=actions.dtype,
                device=self.device,
            )
            if self.guidance_enabled:
                residual_scale = torch.as_tensor(
                    self.residual_velocity_scale,
                    dtype=actions.dtype,
                    device=self.device,
                )
                self.residual_velocity.copy_(actions[..., :3] * residual_scale)
                root_state = self.drone.get_state()[..., :13]
                relative_velocity = root_state[..., 7:10] - (
                    self.net_centre_vel.unsqueeze(1)
                )
                formation_correction = (
                    self.formation_position_gain * self.formation_error
                    - self.formation_velocity_gain * relative_velocity
                )
                requested_velocity = (
                    self.guidance_velocity.unsqueeze(1)
                    + formation_correction
                    + self.residual_velocity
                )
            else:
                requested_velocity = actions[..., :3] * velocity_limit
                self.residual_velocity.copy_(requested_velocity)
                root_state = self.drone.get_state()[..., :13]
            requested_velocity = torch.maximum(
                torch.minimum(requested_velocity, velocity_limit),
                -velocity_limit,
            )
            acceleration_limit = torch.as_tensor(
                self.max_command_acceleration,
                dtype=actions.dtype,
                device=self.device,
            )
            velocity_delta = (requested_velocity - self.command_velocity).clamp(
                min=-acceleration_limit * self.dt,
                max=acceleration_limit * self.dt,
            )
            self.command_velocity.add_(velocity_delta)
            self.command_pos.add_(self.command_velocity * self.dt)
            command_min = torch.as_tensor(
                self.command_position_min,
                dtype=actions.dtype,
                device=self.device,
            )
            command_max = torch.as_tensor(
                self.command_position_max,
                dtype=actions.dtype,
                device=self.device,
            )
            self.command_pos.copy_(
                torch.maximum(
                    torch.minimum(self.command_pos, command_max), command_min
                )
            )
            yaw_rate = (
                self.residual_yaw_rate_scale
                if self.guidance_enabled
                else self.max_command_yaw_rate
            )
            self.command_yaw.add_(
                actions[..., 3:4] * yaw_rate * self.dt
            )
            self.command_yaw.copy_(
                torch.atan2(torch.sin(self.command_yaw), torch.cos(self.command_yaw))
            )
            rotor_commands = self.controller.compute(
                root_state,
                target_pos=self.command_pos,
                target_vel=self.command_velocity,
                target_acc=self._load_feedforward_acceleration(),
                target_yaw=self.command_yaw,
            )
            rotor_commands = torch.nan_to_num(
                rotor_commands, nan=-1.0, posinf=1.0, neginf=-1.0
            ).clamp(-1.0, 1.0)
        else:
            rotor_commands = actions * self.action_scale
        self.last_rotor_commands.copy_(rotor_commands)
        self.effort = self.drone.apply_action(rotor_commands)

    def _get_connection_observation(self):
        """Return optional per-tether learning state and scalar diagnostics."""
        connection = torch.zeros(
            self.num_envs, self.drone.n, 5, device=self.device
        )
        zeros = torch.zeros(self.num_envs, 1, device=self.device)
        return connection, zeros, zeros

    def _get_target_state(self):
        """Return env-local target position and world-frame linear velocity."""
        target_pos, _ = self.get_env_poses(self.target.get_world_poses())
        if hasattr(self.target, "get_velocities"):
            target_vel = self.target.get_velocities(clone=False)[..., :3]
        else:
            target_vel = torch.zeros_like(target_pos)
        return target_pos, target_vel

    def _update_capture_state(self, target_pos, target_vel):
        """Advance supported/released/captured state from current tensor state."""
        self.capture_event.zero_()
        self.miss_event.zero_()
        self.drop_event.zero_()
        geometry = capture_geometry(
            self.net_centre, self.net_normal, target_pos
        )
        self.target_planar_error = geometry["planar_error"]
        self.target_planar_vector = geometry["planar_vector"]
        self.target_normal_gap = geometry["normal_gap"]
        self.target_relative_velocity = target_vel - self.net_centre_vel
        self.target_relative_speed = torch.linalg.vector_norm(
            self.target_relative_velocity, dim=-1, keepdim=True
        )
        self.net_speed = torch.linalg.vector_norm(
            self.net_centre_vel, dim=-1, keepdim=True
        )
        self.staging_position = target_pos.clone()
        self.staging_position[:, 2] -= self.capture_standoff
        objective_vector = self.staging_position - self.net_centre
        self.staging_distance = torch.linalg.vector_norm(
            objective_vector, dim=-1, keepdim=True
        )
        self.staging_direction = torch.nn.functional.normalize(
            objective_vector, dim=-1
        )

        far_mask = self.staging_distance > self.brake_distance
        speed = self.net_speed
        direction_alignment = (
            torch.nn.functional.normalize(self.net_centre_vel, dim=-1)
            * self.staging_direction
        ).sum(dim=-1, keepdim=True)
        self.cruise_speed_sum.add_(torch.where(far_mask, speed, 0.0))
        self.cruise_alignment_sum.add_(
            torch.where(far_mask, direction_alignment, 0.0)
        )
        self.cruise_samples.add_(far_mask.to(torch.float32))

        entered_near = (
            (self.staging_distance <= self.near_distance)
            & ~self.near_entry_recorded
        )
        self.near_entry_speed.copy_(
            torch.where(entered_near, speed, self.near_entry_speed)
        )
        self.near_entry_recorded |= entered_near

        ready = (
            (self.target_planar_error < 0.25)
            & (
                torch.abs(self.target_normal_gap - self.capture_standoff)
                < self.capture_ready_gap_tolerance
            )
            & (self.net_speed < 0.20)
            & (self.net_normal[:, 2:3] > 0.90)
        )
        self.capture_ready_counter.copy_(
            torch.where(
                ready,
                self.capture_ready_counter + 1,
                torch.zeros_like(self.capture_ready_counter),
            )
        )
        episode_duration = self._episode_step_limit() * self.dt
        reached_staging = (
            ready
            & (self.time_to_staging >= episode_duration)
        )
        self.time_to_staging.copy_(
            torch.where(
                reached_staging,
                self.progress_buf.unsqueeze(-1) * self.dt,
                self.time_to_staging,
            )
        )

        mode = self._stage_mode()
        release_enabled = mode in ("near_capture", "full_capture")
        supported = self.capture_phase.unsqueeze(-1) == SUPPORTED
        release = (
            supported
            & release_enabled
            & (self.capture_ready_counter >= self.capture_release_hold_steps)
        )
        self.episode_capture_entry_gap.copy_(
            torch.where(
                release,
                self.target_normal_gap - self.capture_entry_drop_distance,
                self.episode_capture_entry_gap,
            )
        )
        self.capture_phase[release.squeeze(-1)] = RELEASED

        previous_gap = torch.where(
            torch.isfinite(self.previous_normal_gap),
            self.previous_normal_gap,
            self.target_normal_gap + 1.0e-3,
        )
        normal_relative_speed = (
            self.target_relative_velocity * self.net_normal
        ).sum(dim=-1, keepdim=True)
        transition_masks = capture_transition_masks(
            phase=self.capture_phase,
            previous_gap=previous_gap,
            normal_gap=self.target_normal_gap,
            normal_relative_speed=normal_relative_speed,
            planar_error=self.target_planar_error,
            relative_speed=self.target_relative_speed,
            target_height=target_pos[:, 2:3],
            entry_gap=self.episode_capture_entry_gap,
            capture_radius=self.capture_planar_radius,
            drop_radius=self.capture_drop_radius,
            impact_speed_limit=self.capture_impact_speed_limit,
        )
        valid_crossing = transition_masks["capture"]
        if valid_crossing.any():
            captured_envs = valid_crossing.squeeze(-1)
            self.capture_phase[captured_envs] = CAPTURED
            self.capture_event[captured_envs] = True
            self.capture_impact_speed[captured_envs] = (
                self.target_relative_speed[captured_envs]
            )

        failure_transitions_enabled = capture_failures_enabled(mode)
        missed = transition_masks["missed"] & failure_transitions_enabled
        if missed.any():
            missed_envs = missed.squeeze(-1)
            self.capture_phase[missed_envs] = MISSED
            self.miss_event[missed_envs] = True

        dropped = transition_masks["dropped"] & failure_transitions_enabled
        if dropped.any():
            dropped_envs = dropped.squeeze(-1)
            self.capture_phase[dropped_envs] = DROPPED
            self.drop_event[dropped_envs] = True

        captured = self.capture_phase.unsqueeze(-1) == CAPTURED
        self.capture_stable = (
            captured
            & (self.target_planar_error < self.capture_planar_radius)
            & (self.target_relative_speed < self.capture_relative_speed_limit)
            & (self.target_normal_gap > -0.05)
            & (
                self.target_normal_gap
                < self.capture_rest_offset + 0.15
            )
            & (self.net_normal[:, 2:3] > 0.85)
        )
        self.capture_hold_counter.copy_(
            torch.where(
                self.capture_stable,
                self.capture_hold_counter + 1,
                torch.zeros_like(self.capture_hold_counter),
            )
        )
        self.previous_normal_gap.copy_(self.target_normal_gap.detach())
        return ready

    def _compute_state_and_obs(self):
        drone_states = self.drone.get_state()

        # Subclasses can provide the same ordered grid state from a different
        # physical representation (for example a GPU particle cloth).
        net_pos_world, net_vel = self._get_net_grid_state()
        target_pos, target_vel = self._get_target_state()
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
            & torch.isfinite(target_pos).flatten(1).all(-1)
            & torch.isfinite(target_vel).flatten(1).all(-1)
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
        target_pos = torch.where(
            self._invalid_state, torch.zeros_like(target_pos), target_pos
        )
        target_vel = torch.where(
            self._invalid_state, torch.zeros_like(target_vel), target_vel
        )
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

        ready_candidate = self._update_capture_state(target_pos, target_vel)
        self.target_pos_current = target_pos
        self.target_vel_current = target_vel

        if self.observe_connection_errors:
            connection_obs, attachment_error, virtual_edge_error = (
                self._get_connection_observation()
            )
        else:
            connection_obs = None
            attachment_error = torch.zeros(
                self.num_envs, 1, device=self.device
            )
            virtual_edge_error = torch.zeros_like(attachment_error)
        self.attachment_error_current = attachment_error
        self.virtual_edge_error_current = virtual_edge_error

        # Relative positions
        drone_pos = self.drone_states[..., :3]  # (num_envs, n, 3)
        net_centre_rpos = self.net_centre.unsqueeze(1) - drone_pos  # drone → net centre
        target_rpos = target_pos.unsqueeze(1) - drone_pos  # drone → target (n, 3)
        self.formation_error.copy_(
            self.formation_reference
            - (drone_pos - self.net_centre.unsqueeze(1))
        )
        self.guidance_velocity.copy_(
            compute_guidance_velocity(
                staging_error=self.staging_position - self.net_centre,
                net_velocity=self.net_centre_vel,
                phase=self.capture_phase,
                planar_vector=self.target_planar_vector,
                net_normal=self.net_normal,
                cruise_speed=self.cruise_speed,
                brake_distance=self.brake_distance,
                near_distance=self.near_distance,
                near_speed=self.near_speed,
                vertical_speed=self.guidance_vertical_speed,
                vertical_gain=self.guidance_vertical_gain,
                vertical_damping=self.guidance_vertical_damping,
                near_position_gain=self.guidance_near_position_gain,
                near_velocity_gain=self.guidance_near_velocity_gain,
                release_planar_gain=self.guidance_release_planar_gain,
                release_damping=self.guidance_release_damping,
                scoop_speed=self.guidance_scoop_speed,
            )
        )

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

        capture_reward = self.reward_mode in ("capture_v1", "capture_v2")
        if capture_reward:
            capture_phase_obs = phase_one_hot(self.capture_phase).unsqueeze(1).expand(
                -1, self.drone.n, -1
            )
            target_velocity_obs = target_vel.unsqueeze(1).expand(
                -1, self.drone.n, -1
            )
            target_obs = torch.cat(
                [target_rpos, target_velocity_obs, capture_phase_obs], dim=-1
            )
        else:
            target_obs = torch.cat(
                [
                    target_rpos,
                    self.target_heading_vec.unsqueeze(1).expand(
                        -1, self.drone.n, -1
                    ),
                ],
                dim=-1,
            )
        obs["obs_target"] = target_obs.unsqueeze(2)
        if capture_reward:
            ready_progress = (
                self.capture_ready_counter.to(torch.float32)
                / max(self.capture_release_hold_steps, 1)
            ).clamp(max=1.0)
            hold_progress = (
                self.capture_hold_counter.to(torch.float32)
                / max(self.capture_hold_steps, 1)
            ).clamp(max=1.0)
            guidance_obs = torch.cat(
                [
                    (self.staging_position - self.net_centre)
                    .unsqueeze(1)
                    .expand(-1, self.drone.n, -1),
                    self.guidance_velocity.unsqueeze(1).expand(
                        -1, self.drone.n, -1
                    ),
                    self.formation_error,
                    ready_progress.unsqueeze(1).expand(-1, self.drone.n, -1),
                    hold_progress.unsqueeze(1).expand(-1, self.drone.n, -1),
                ],
                dim=-1,
            )
            obs["obs_guidance"] = guidance_obs.unsqueeze(2)
        if connection_obs is not None:
            obs["obs_connection"] = connection_obs.unsqueeze(2)
        if self.control_mode == "lee_velocity":
            if capture_reward:
                command_obs = torch.cat(
                    [
                        self.command_pos - drone_pos,
                        self.command_velocity,
                        self.command_yaw,
                    ],
                    dim=-1,
                )
            else:
                command_obs = torch.cat(
                    [self.command_pos - drone_pos, self.command_yaw], dim=-1
                )
            obs["obs_command"] = command_obs.unsqueeze(2)

        # ---- Assemble centralized critic observation ----
        state = TensorDict({}, self.num_envs)
        state["state_drones"] = obs["obs_self"].squeeze(2)  # (num_envs, n, state_dim)
        state["state_net"] = torch.cat([
            target_pos - self.net_centre,   # (N, 3): net centre relative to target
            self.net_centre_vel,            # (N, 3)
            self.net_normal,                # (N, 3)
        ], dim=-1).unsqueeze(1)  # (num_envs, 1, 9)
        if capture_reward:
            state_target = torch.cat(
                [target_pos, target_vel, phase_one_hot(self.capture_phase)],
                dim=-1,
            )
        else:
            state_target = torch.cat(
                [target_pos, self.target_heading_vec], dim=-1
            )
        state["state_target"] = state_target.unsqueeze(1)
        if capture_reward:
            state["state_guidance"] = guidance_obs
        if connection_obs is not None:
            state["state_connection"] = connection_obs
        if self.control_mode == "lee_velocity":
            state["state_command"] = command_obs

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
        self.stats["action_mean"].lerp_(
            self.last_actions.mean(dim=(-1, -2), keepdim=False).unsqueeze(-1),
            (1 - self.alpha),
        )
        action_saturation = (self.last_actions.abs() >= 0.98).float().mean(
            dim=(-1, -2), keepdim=False
        ).unsqueeze(-1)
        self.stats["action_saturation"].lerp_(
            action_saturation, (1 - self.alpha)
        )
        rotor_command_mean = self.last_rotor_commands.mean(
            dim=(-1, -2), keepdim=False
        ).unsqueeze(-1)
        rotor_command_saturation = (
            self.last_rotor_commands.abs() >= 0.98
        ).float().mean(dim=(-1, -2), keepdim=False).unsqueeze(-1)
        self.stats["rotor_command_mean"].lerp_(
            rotor_command_mean, (1 - self.alpha)
        )
        self.stats["rotor_command_saturation"].lerp_(
            rotor_command_saturation, (1 - self.alpha)
        )
        throttle_mean = self.drone.throttle.mean(
            dim=(-1, -2), keepdim=False
        ).unsqueeze(-1)
        self.stats["throttle_mean"].lerp_(throttle_mean, (1 - self.alpha))
        self.stats["effort_mean"].lerp_(
            self.effort.mean(-1, keepdim=True), (1 - self.alpha)
        )
        self.stats["attachment_error"].lerp_(
            attachment_error, (1 - self.alpha)
        )
        self.stats["virtual_edge_error"].lerp_(
            virtual_edge_error, (1 - self.alpha)
        )
        self.stats["curriculum_stage"][:] = float(self.curriculum_stage)
        cruise_samples = self.cruise_samples.clamp_min(1.0)
        self.stats["capture_phase"][:] = self.capture_phase.unsqueeze(-1).float()
        self.stats["staging_error"][:] = self.staging_distance
        self.stats["planar_error"][:] = self.target_planar_error
        self.stats["normal_gap"][:] = self.target_normal_gap
        self.stats["net_speed"][:] = self.net_speed
        self.stats["hover_error"][:] = torch.linalg.vector_norm(
            self.net_centre - self.hover_reference, dim=-1, keepdim=True
        )
        self.stats["net_uprightness"][:] = self.net_normal[:, 2:3]
        self.stats["target_relative_speed"][:] = self.target_relative_speed
        self.stats["capture_impact_speed"][:] = self.capture_impact_speed
        self.stats["cruise_speed"][:] = self.cruise_speed_sum / cruise_samples
        self.stats["cruise_alignment"][:] = (
            self.cruise_alignment_sum / cruise_samples
        )
        self.stats["near_speed"][:] = self.near_entry_speed
        self.stats["time_to_staging"][:] = self.time_to_staging
        self.stats["release_progress"][:] = (
            self.capture_ready_counter.to(torch.float32)
            / max(self.capture_release_hold_steps, 1)
        ).clamp(max=1.0)
        self.stats["capture_hold_progress"][:] = (
            self.capture_hold_counter.to(torch.float32)
            / max(self.capture_hold_steps, 1)
        ).clamp(max=1.0)
        self.stats["empty_episode"][:] = (~self.episode_preloaded).float()
        self.stats["loaded_episode"][:] = self.episode_preloaded.float()
        stage = self._current_curriculum_config() or {}
        self.stats["preloaded_probability"][:] = float(
            stage.get("captured_mix_probability", 0.0)
        )
        self.stats["far_episode"][:] = (
            (self.initial_horizontal_distance >= 8.3).float()
            if self._stage_mode() == "full_capture"
            else 0.0
        )
        self._ready_candidate = ready_candidate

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
        if self.reward_mode == "legacy":
            return self._compute_legacy_reward_and_done()

        if self.reward_mode in ("capture_v1", "capture_v2"):
            return self._compute_capture_reward_and_done()

        if self.reward_mode != "flight_v2":
            raise ValueError(f"Unknown NetCapture reward_mode: {self.reward_mode}")

        target_pos, _ = self.get_env_poses(self.target.get_world_poses())
        N, K = self.num_envs, self.drone.n
        dist = torch.norm(self.net_centre - target_pos, dim=-1, keepdim=True)
        self.net_target_dist = dist
        alignment = (self.net_normal * self.target_heading_vec).sum(
            dim=-1, keepdim=True
        )
        uprightness = torch.square(
            (self.drone.up[..., 2] + 1.0) / 2.0
        ).mean(-1, keepdim=True)
        min_separation = self.drone_pdist.min(dim=-2).values.min(dim=-2).values

        previous_distance = torch.where(
            torch.isfinite(self.previous_net_target_dist),
            self.previous_net_target_dist,
            dist.detach(),
        )
        terms = compute_flight_reward_terms(
            distance=dist,
            previous_distance=previous_distance,
            alignment=alignment,
            uprightness=uprightness,
            mean_effort=self.effort.mean(-1, keepdim=True),
            min_separation=min_separation,
            action_smoothness=self.action_change,
            distance_scale=self.reward_distance_scale,
            distance_weight=self.reward_distance_weight,
            progress_weight=self.reward_progress_weight,
            progress_clip=self.reward_progress_clip,
            heading_weight=self.reward_heading_weight,
            upright_weight=self.reward_up_weight,
            survival_weight=self.reward_survival_weight,
            effort_weight=self.reward_effort_weight,
            hover_effort=self.hover_effort,
            separation_weight=self.reward_separation_weight,
            safe_distance=self.safe_distance,
            smoothness_weight=self.reward_action_smoothness_weight,
        )
        self.previous_net_target_dist.copy_(dist.detach())

        ground_failure = (self.drone_states[..., 2] < 0.2).any(
            -1, keepdim=True
        )
        range_failure = dist > self.reset_thres
        failure = ground_failure | range_failure

        stage = self._current_curriculum_config()
        success_enabled = bool(
            stage.get("success_enabled", False) if stage is not None else True
        )
        success_candidate = (
            (dist < self.success_distance)
            & (torch.linalg.vector_norm(
                self.net_centre_vel, dim=-1, keepdim=True
            ) < self.success_speed)
            & (alignment > self.success_alignment)
            & ~ground_failure
        )
        if success_enabled:
            self.success_counter.copy_(
                torch.where(
                    success_candidate,
                    self.success_counter + 1,
                    torch.zeros_like(self.success_counter),
                )
            )
        else:
            self.success_counter.zero_()
        success = success_enabled & (
            self.success_counter >= self.success_hold_steps
        )

        r_total = terms["total"] + success.float() * self.success_bonus
        r_total = torch.where(
            failure, torch.full_like(r_total, self.failure_reward), r_total
        )
        r_total = torch.where(
            self._bad_state,
            torch.full_like(r_total, self.invalid_state_reward),
            r_total,
        )
        reward = r_total.unsqueeze(1).expand(N, K, 1)

        terminated = failure | success | self._bad_state
        truncated = (self.progress_buf >= self.max_episode_length).unsqueeze(-1)

        self.stats["return"].add_(reward.mean(1))
        self.stats["episode_len"][:] = self.progress_buf.unsqueeze(-1)
        self.stats["reward_distance"].add_(terms["distance"])
        self.stats["reward_progress"].add_(terms["progress"])
        self.stats["reward_survival"].add_(terms["survival"])
        self.stats["reward_effort"].add_(terms["effort"])
        self.stats["reward_separation"].add_(terms["separation"])
        self.stats["success"].add_(success.float())
        self.stats["failure"].add_(failure.float())
        self.stats["safety_failure"].add_(self._bad_state.float())

        return TensorDict(
            {
                "agents": {"reward": reward},
                "done": terminated | truncated,
                "terminated": terminated,
                "truncated": truncated,
            },
            self.batch_size,
        )

    def _compute_capture_reward_and_done(self):
        """Three-stage residual-guidance objective with zero-optimal costs."""
        N, K = self.num_envs, self.drone.n
        mode = self._stage_mode()
        normal_up = self.net_normal[:, 2:3].clamp(-1.0, 1.0)
        uprightness = torch.square(
            (self.drone.up[..., 2] + 1.0) / 2.0
        ).mean(-1, keepdim=True)
        min_separation = self.drone_pdist.min(dim=-2).values.min(dim=-2).values
        nominal_effort = max(float(self.hover_effort), 1.0e-6)
        effort_error = (
            self.effort.mean(-1, keepdim=True) - nominal_effort
        ) / nominal_effort
        reward_effort = -self.reward_effort_weight * effort_error.square()
        reward_separation = -self.reward_separation_weight * torch.square(
            (self.safe_distance - min_separation).clamp_min(0.0)
        )
        reward_upright = -self.reward_up_weight * (1.0 - uprightness)

        objective_distance = self.staging_distance
        previous_distance = torch.where(
            torch.isfinite(self.previous_net_target_dist),
            self.previous_net_target_dist,
            objective_distance.detach(),
        )
        guided_terms = compute_guided_reward_terms(
            distance=objective_distance,
            previous_distance=previous_distance,
            net_velocity=self.net_centre_vel,
            reference_velocity=self.guidance_velocity,
            formation_error=self.formation_error,
            net_up=normal_up,
            attachment_error=self.attachment_error_current,
            virtual_edge_error=self.virtual_edge_error_current,
            residual_velocity=self.residual_velocity,
            action_smoothness=self.drone.throttle_difference.mean(
                -1, keepdim=True
            ),
            progress_weight=self.reward_progress_weight,
            progress_clip=self.reward_progress_clip,
            velocity_weight=self.guided_velocity_weight,
            formation_weight=self.guided_formation_weight,
            tilt_weight=self.guided_tilt_weight,
            connection_weight=self.guided_connection_weight,
            attachment_error_scale=self.guided_attachment_error_scale,
            virtual_edge_error_scale=self.guided_virtual_edge_error_scale,
            residual_weight=self.guided_residual_weight,
            smoothness_weight=self.reward_action_smoothness_weight,
            time_penalty=self.capture_time_penalty,
        )
        self.previous_net_target_dist.copy_(objective_distance.detach())

        phase_terms = compute_capture_phase_reward_terms(
            phase=self.capture_phase,
            planar_error=self.target_planar_error,
            normal_gap=self.target_normal_gap,
            relative_speed=self.target_relative_speed,
            entry_gap=self.episode_capture_entry_gap,
            rest_offset=self.loaded_equilibrium_gap,
            planar_weight=self.guided_phase_planar_weight,
            gap_weight=self.guided_phase_gap_weight,
            relative_speed_weight=self.guided_phase_relative_speed_weight,
        )
        supported = self.capture_phase.unsqueeze(-1) == SUPPORTED
        reward_task = (
            guided_terms["total"]
            - guided_terms["progress"]
            + torch.where(supported, guided_terms["progress"], 0.0)
            + phase_terms["total"]
            + reward_effort
            + reward_separation
            + reward_upright
        )
        reward_capture = (
            self.capture_event.to(torch.float32) * self.capture_event_bonus
        )
        if mode == "approach":
            self.success_counter.copy_(self.capture_ready_counter)
            success = self.success_counter >= self.capture_release_hold_steps
        else:
            success = self.capture_hold_counter >= self.capture_hold_steps

        ground_failure = (self.drone_states[..., 2] < 0.20).any(
            -1, keepdim=True
        )
        range_failure = objective_distance > self.reset_thres
        capture_failure = (
            (self.capture_phase.unsqueeze(-1) == MISSED)
            | (self.capture_phase.unsqueeze(-1) == DROPPED)
        )
        failure = ground_failure | range_failure | capture_failure

        r_total = reward_task + reward_capture
        r_total = r_total + success.to(torch.float32) * self.capture_success_bonus
        r_total = torch.where(
            failure, torch.full_like(r_total, self.failure_reward), r_total
        )
        r_total = torch.where(
            self._bad_state,
            torch.full_like(r_total, self.invalid_state_reward),
            r_total,
        )
        reward = r_total.unsqueeze(1).expand(N, K, 1)
        terminated = failure | success | self._bad_state
        truncated = (
            self.progress_buf >= self._episode_step_limit()
        ).unsqueeze(-1)

        self.stats["return"].add_(reward.mean(1))
        self.stats["episode_len"][:] = self.progress_buf.unsqueeze(-1)
        self.stats["reward_distance"].add_(0.0)
        self.stats["reward_progress"].add_(guided_terms["progress"])
        self.stats["reward_velocity"].add_(guided_terms["velocity"])
        self.stats["reward_capture"].add_(reward_capture)
        self.stats["reward_stability"].add_(phase_terms["total"])
        self.stats["stability_progress"][:] = (
            self.capture_hold_counter.to(torch.float32)
            / max(self.capture_hold_steps, 1)
        ).clamp(max=1.0)
        self.stats["reward_survival"].add_(0.0)
        self.stats["reward_effort"].add_(
            reward_effort
        )
        self.stats["reward_separation"].add_(reward_separation)
        self.stats["success"].add_(success.to(torch.float32))
        self.stats["stage_success"].add_(success.to(torch.float32))
        self.stats["failure"].add_(failure.to(torch.float32))
        self.stats["safety_failure"].add_(self._bad_state.to(torch.float32))
        self.stats["capture_success"].add_(
            (success & (mode in ("near_capture", "full_capture"))).to(
                torch.float32
            )
        )
        self.stats["capture_event"].add_(
            self.capture_event.to(torch.float32)
        )
        self.stats["miss_failure"].add_(self.miss_event.to(torch.float32))
        self.stats["drop_failure"].add_(self.drop_event.to(torch.float32))
        if mode == "full_capture":
            self.stats["far_success"].add_(
                (
                    success
                    & (self.initial_horizontal_distance >= 8.3)
                ).to(torch.float32)
            )
        self.stats["empty_success"].add_(
            (success & ~self.episode_preloaded).to(torch.float32)
        )
        self.stats["loaded_success"].add_(
            (success & self.episode_preloaded).to(torch.float32)
        )

        return TensorDict(
            {
                "agents": {"reward": reward},
                "stats": self.stats.clone(),
                "done": terminated | truncated,
                "terminated": terminated,
                "truncated": truncated,
            },
            self.batch_size,
        )

    def _compute_legacy_reward_and_done(self):
        """Original reward retained for the rigid-body regression baseline."""
        target_pos, _ = self.get_env_poses(self.target.get_world_poses())
        N, K = self.num_envs, self.drone.n
        dist = torch.norm(self.net_centre - target_pos, dim=-1, keepdim=True)
        self.net_target_dist = dist
        r_pos = torch.exp(-dist * self.reward_distance_scale)
        alignment = (self.net_normal * self.target_heading_vec).sum(
            dim=-1, keepdim=True
        )
        r_head = torch.square((alignment + 1) / 2)
        r_up = torch.square((self.drone.up[..., 2] + 1) / 2).mean(
            -1, keepdim=True
        )
        r_eff = -self.reward_effort_weight * self.effort.mean(
            -1, keepdim=True
        )
        separation = self.drone_pdist.min(dim=-2).values.min(dim=-2).values
        r_sep = torch.square((separation / self.safe_distance).clamp(0, 1))
        r_smooth = -self.reward_action_smoothness_weight * (
            self.drone.throttle_difference.mean(-1, keepdim=True)
        )
        r_total = (
            self.reward_coverage_weight * r_pos
            + self.reward_descend_weight * r_pos * r_head
            + self.reward_up_weight * r_up
            + r_eff
            + r_smooth
        ) * r_sep
        reward = r_total.unsqueeze(1).expand(N, K, 1)
        misbehave = (
            (self.drone_states[..., 2] < 0.2).any(-1, keepdim=True)
            | (dist > self.reset_thres)
        )
        terminated = misbehave | self._bad_state
        truncated = (self.progress_buf >= self.max_episode_length).unsqueeze(-1)
        reward = torch.where(
            self._bad_state.unsqueeze(-1),
            torch.full_like(reward, self.invalid_state_reward),
            reward,
        )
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
