# MIT License
#
# Copyright (c) 2026 Jiaqi Yang, University of Defense Technology

import logging

import omni.usd
import torch
import torch.distributions as D
from pxr import Gf, UsdGeom, UsdPhysics

import omni_drones.utils.kit as kit_utils
import omni_drones.utils.scene as scene_utils
from omni_drones.envs.isaac_env import IsaacEnv
from omni_drones.robots.drone import MultirotorBase
from omni_drones.utils.torch import quat_rotate
from omni_drones.views import RigidPrimView

from .capture import CAPTURED, RELEASED, compute_capture_proxy_force
from .net_capture import NetCapture
from .tree_utils import NetCaptureTreeCfg, NetCaptureTreeGroup


class NetCaptureCloth(NetCapture):
    """NetCapture articulation-tree fallback backend.

    Isaac Sim 4.1 particle cloth is retained as an investigated prototype, but
    PhysX corrupts its particles when a cloth attachment targets an
    articulation link.  This task therefore uses the fallback specified for
    that failure mode: one acyclic net articulation, four tether articulations,
    and symmetric GPU spring-damper coupling.  The task name retains ``Cloth``
    so checkpoints and Hydra entry points from the particle prototype remain
    structurally compatible.
    """

    def __init__(self, cfg, headless):
        self.defer_render = True
        self._configure_task(cfg)
        self.net_rows = cfg.task.net_rows
        self.net_cols = cfg.task.net_cols
        self.n_nodes = self.net_rows * self.net_cols

        # Call IsaacEnv directly: NetCapture.__init__ initializes rigid-node views.
        IsaacEnv.__init__(self, cfg, headless)
        self.group.initialize()

        self.target = RigidPrimView(
            "/World/envs/.*/target",
            reset_xform_properties=False,
            shape=(-1,),
        )
        self.target.initialize()

        self._settle_empty_net_template()
        self.init_drone_pos, _ = self.drone.get_world_poses(clone=True)
        self.init_group_pos, self.init_group_rot = self.group.get_world_poses(clone=True)
        self.init_group_vels = torch.zeros_like(self.group.get_velocities(clone=True))
        self.init_joint_pos = self.group.get_joint_positions(clone=True)
        self.init_joint_vels = torch.zeros_like(
            self.group.get_joint_velocities(clone=True)
        )
        self.init_net_root_pos, self.init_net_root_rot = (
            self.group.net_articulation_view.get_world_poses(clone=True)
        )
        self.init_net_root_vels = torch.zeros_like(
            self.group.net_articulation_view.get_velocities(clone=True)
        )
        self.init_net_joint_pos = (
            self.group.net_articulation_view.get_joint_positions(clone=True)
        )
        self.init_net_joint_vels = torch.zeros_like(
            self.group.net_articulation_view.get_joint_velocities(clone=True)
        )
        settled_net_pos, _ = self.group.net_nodes_view.get_world_poses(clone=True)
        self.init_net_centre = (
            settled_net_pos[:, : self.n_nodes].mean(dim=1)
            - self.envs_positions
        )
        init_offset_cfg = cfg.task.get("init_drone_offset", [1.0, 1.0, 0.5])
        self.init_pos_dist = D.Uniform(
            torch.tensor(init_offset_cfg, device=self.device) * -1,
            torch.tensor(init_offset_cfg, device=self.device),
        )
        self.target_pos_dist = D.Uniform(
            torch.tensor([-1.0, -1.0, 4.5], device=self.device),
            torch.tensor([1.0, 1.0, 5.5], device=self.device),
        )
        self.target_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.target_heading_vec = torch.zeros(self.num_envs, 3, device=self.device)
        self.alpha = 0.8
        self._initialize_task_runtime()
        if self.curriculum_enabled:
            self.reset_thres = max(self.reset_thres, 10.0)
        safety = cfg.task.get("safety", {})
        self.max_attachment_error = safety.get("max_attachment_error", 0.10)
        self.max_virtual_edge_error = safety.get("max_virtual_edge_error", 0.15)
        self.max_net_speed = safety.get("max_net_speed", 25.0)
        self.max_drone_speed = safety.get("max_drone_speed", 25.0)
        self.max_drone_angular_speed = safety.get(
            "max_drone_angular_speed", 50.0
        )
        self.max_abs_position = safety.get("max_abs_position", 20.0)
        capture = cfg.task.get("capture", {})
        self.capture_proxy_stiffness = float(
            capture.get("proxy_stiffness", 8.0)
        )
        self.capture_proxy_damping = float(capture.get("proxy_damping", 0.6))
        self.capture_proxy_max_force = float(
            capture.get("proxy_max_force", 1.5)
        )
        centre_rows = (self.net_rows // 2 - 1, self.net_rows // 2)
        centre_cols = (self.net_cols // 2 - 1, self.net_cols // 2)
        self.capture_node_indices = torch.tensor(
            [
                row * self.net_cols + col
                for row in centre_rows
                for col in centre_cols
            ],
            dtype=torch.long,
            device=self.device,
        )
        self.last_capture_force = torch.zeros(
            self.num_envs, 3, device=self.device
        )

    def _design_scene(self):
        drone_model_cfg = self.cfg.task.drone_model
        self.drone, self.controller = MultirotorBase.make(
            drone_model_cfg.name, drone_model_cfg.controller
        )
        self.drone.is_articulation = False

        tree = self.cfg.task.tree
        group_cfg = NetCaptureTreeCfg(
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
            node_mass=tree.node_mass,
            corner_mass=tree.corner_mass,
            edge_damping=tree.edge_damping,
            edge_stiffness=tree.edge_stiffness,
            rope_damping=tree.rope_damping,
            rope_stiffness=tree.rope_stiffness,
            virtual_edge_stiffness=tree.virtual_edge_stiffness,
            virtual_edge_damping=tree.virtual_edge_damping,
            virtual_edge_max_force=tree.virtual_edge_max_force,
            attachment_stiffness=tree.attachment_stiffness,
            attachment_damping=tree.attachment_damping,
            attachment_max_force=tree.attachment_max_force,
        )
        self.group = NetCaptureTreeGroup(drone=self.drone, cfg=group_cfg)

        # A partially colliding system is physically inconsistent: net-node
        # contacts destabilize the 36-link articulation, while leaving only the
        # drones collidable tears the soft cross-articulation coupling at ground
        # impact. Valid episodes terminate before touchdown, so this backend
        # keeps the ground visible but disables its collision by default.
        scene_utils.design_scene(
            ground_restitution=0.0,
            ground_collision=tree.get("ground_collision", False),
        )
        self.group.spawn(
            translations=[(0.0, 0.0, 3.0)],
            enable_collision=tree.get("node_collision", True),
        )
        self._create_target_body()
        return ["/World/defaultGroundPlane"]

    def _create_target_body(self):
        stage = omni.usd.get_context().get_stage()
        target_size = self.cfg.task.get("target_size", [0.3, 0.3, 0.3])
        target = UsdGeom.Cube.Define(stage, "/World/envs/env_0/target")
        target.CreateSizeAttr(1.0)
        target.CreateDisplayColorAttr().Set([(0.8, 0.1, 0.1)])
        target.AddTranslateOp().Set(Gf.Vec3f(0.0, 0.0, 2.0))
        target.AddOrientOp().Set(Gf.Quatf(1.0))
        target.AddScaleOp().Set(Gf.Vec3f(*target_size))
        target_prim = target.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(target_prim)
        UsdPhysics.MassAPI.Apply(target_prim).CreateMassAttr().Set(
            self.target_mass
        )
        kit_utils.set_rigid_body_properties(
            str(target_prim.GetPath()),
            disable_gravity=True,
            solver_position_iteration_count=self.cfg.task.get(
                "solver_position_iteration_count", 16
            ),
            solver_velocity_iteration_count=self.cfg.task.get(
                "solver_velocity_iteration_count", 4
            ),
            max_linear_velocity=10.0,
            max_angular_velocity=10.0,
        )

    def _post_clone(self):
        """Re-author cloned physics groups before the first PhysX parse.

        GridCloner either omits the cloned net articulation links when physics
        replication is disabled, or omits the referenced drone base links when
        it is enabled. Building env_1..N explicitly gives every articulation an
        authored USD owner while retaining the cloned target rigid bodies.
        """
        if self.num_envs <= 1:
            return
        stage = omni.usd.get_context().get_stage()
        old_group_paths = [
            f"{env_path}/{self.group.name}_0" for env_path in self.envs_prim_paths[1:]
        ]
        for old_group_path in old_group_paths:
            stage.OverridePrim(old_group_path).SetActive(False)
        group_paths = [
            f"{env_path}/{self.group.name}_1" for env_path in self.envs_prim_paths[1:]
        ]
        self.group.spawn(
            translations=[(0.0, 0.0, 3.0)] * len(group_paths),
            prim_paths=group_paths,
            enable_collision=self.cfg.task.tree.get("node_collision", False),
        )
        # ``n`` denotes items per environment, not the total authored count.
        self.group.n = self.cfg.task.num_drones
        self.drone.n = self.cfg.task.num_drones

    def _settle_empty_net_template(self):
        """Let the empty suspended net sag before caching the reset template."""
        if self.equilibrium_settle_steps <= 0:
            return
        if self.control_mode != "lee_velocity" or self.controller is None:
            raise ValueError(
                "equilibrium settling requires control_mode=lee_velocity"
            )
        self.controller = self.controller.to(self.device)
        root_state = self.drone.get_state()[..., :13]
        hold_position = root_state[..., :3].clone()
        hold_velocity = torch.zeros_like(hold_position)
        hold_yaw = torch.zeros(
            *hold_position.shape[:-1], 1, device=self.device
        )
        target_acc = torch.zeros_like(hold_position)
        drone_mass = self.controller.mass.to(self.device).reshape(-1)[0]
        target_acc[..., 2] = (
            self.gravity_magnitude
            * self.empty_suspended_mass
            / float(self.drone.n)
            / drone_mass.clamp_min(1.0e-6)
        )
        for _ in range(self.equilibrium_settle_steps):
            root_state = self.drone.get_state()[..., :13]
            rotor_commands = self.controller.compute(
                root_state,
                target_pos=hold_position,
                target_vel=hold_velocity,
                target_acc=target_acc,
                target_yaw=hold_yaw,
            )
            rotor_commands = torch.nan_to_num(
                rotor_commands, nan=-1.0, posinf=1.0, neginf=-1.0
            ).clamp(-1.0, 1.0)
            self.drone.apply_action(rotor_commands)
            self.group.apply_net_forces(include_virtual_edges=True)
            self.sim.step(render=False)
        settled_state = self.drone.get_state()[..., :13]
        net_pos, _ = self.group.net_nodes_view.get_world_poses(clone=True)
        if not torch.isfinite(settled_state).all() or not torch.isfinite(net_pos).all():
            raise RuntimeError(
                "NetCapture equilibrium settling produced a non-finite state"
            )
        logging.info(
            "Cached NetCapture empty-net equilibrium after %s physics steps",
            self.equilibrium_settle_steps,
        )

    def _reset_idx(self, env_ids: torch.Tensor):
        self.group._reset_idx(env_ids)

        offset = self.init_pos_dist.sample((len(env_ids),))
        initial_net_centre = self._initial_net_centre_for_reset(env_ids, offset)
        self._sample_episode_variants(env_ids)
        target_pos = self._sample_target_positions(env_ids, initial_net_centre)
        target_pos = self._reset_capture_runtime(
            env_ids, target_pos, initial_net_centre
        )
        self.target_pos[env_ids] = target_pos
        root_pos = self.init_group_pos[env_ids] + offset.unsqueeze(1)
        self.group.set_world_poses(
            root_pos,
            self.init_group_rot[env_ids],
            env_ids,
        )
        self.group.set_velocities(self.init_group_vels[env_ids], env_ids)
        # Restore the captured articulation coordinates, not a hard-coded zero
        # vector. Merely translating the root preserves the *current* rope
        # shape, causing joint deformation to accumulate across short RL
        # episodes until an articulation becomes non-finite.
        self.group.set_joint_positions(self.init_joint_pos[env_ids], env_ids)
        self.group.set_joint_velocities(self.init_joint_vels[env_ids], env_ids)

        net_root_pos = self.init_net_root_pos[env_ids] + offset.unsqueeze(1)
        self.group.net_articulation_view.set_world_poses(
            net_root_pos,
            self.init_net_root_rot[env_ids],
            env_indices=env_ids,
        )
        self.group.net_articulation_view.set_velocities(
            self.init_net_root_vels[env_ids], env_indices=env_ids
        )
        self.group.net_articulation_view.set_joint_positions(
            self.init_net_joint_pos[env_ids], env_indices=env_ids
        )
        self.group.net_articulation_view.set_joint_velocities(
            self.init_net_joint_vels[env_ids], env_indices=env_ids
        )

        heading_vec = torch.zeros(len(env_ids), 3, device=self.device)
        heading_vec[:, 2] = 1.0
        self.target_heading_vec[env_ids] = heading_vec

        world_pos = target_pos + self.envs_positions[env_ids]
        target_rot = torch.zeros(len(env_ids), 4, device=self.device)
        target_rot[:, 0] = 1.0
        self.target.set_world_poses(
            positions=world_pos,
            orientations=target_rot,
            env_indices=env_ids,
        )
        self.target.set_velocities(
            torch.zeros(len(env_ids), 6, device=self.device), env_ids
        )
        self.stats[env_ids] = 0.0
        self.previous_net_target_dist[env_ids] = float("nan")
        self.success_counter[env_ids] = 0
        drone_world_pos = self.init_drone_pos[env_ids] + offset.unsqueeze(1)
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
        self.last_capture_force[env_ids] = 0.0
        self._apply_reset_hold_forces(env_ids)

    def _apply_reset_hold_forces(self, env_ids):
        """Prime the force buffers used by IsaacEnv's reset-commit step."""
        if self.control_mode != "lee_velocity":
            return
        root_state = self.drone.get_state()[..., :13]
        rotor_commands = self.last_rotor_commands.clone()
        reset_commands = self.controller.compute(
            root_state[env_ids],
            target_pos=self.command_pos[env_ids],
            target_vel=torch.zeros_like(self.command_velocity[env_ids]),
            target_acc=self._load_feedforward_acceleration()[env_ids],
            target_yaw=self.command_yaw[env_ids],
        )
        reset_commands = torch.nan_to_num(
            reset_commands, nan=-1.0, posinf=1.0, neginf=-1.0
        ).clamp(-1.0, 1.0)
        rotor_commands[env_ids] = reset_commands
        self.last_rotor_commands[env_ids] = reset_commands
        self.effort = self.drone.apply_action(rotor_commands)
        node_forces, target_forces = self._compute_capture_proxy_forces()
        self.group.apply_net_forces(
            include_virtual_edges=True,
            external_node_forces=node_forces,
        )
        self.target.apply_forces(target_forces, is_global=True)

    def _get_net_grid_state(self):
        positions, _ = self.group.net_nodes_view.get_world_poses(clone=False)
        velocities = self.group.net_nodes_view.get_velocities(clone=False)
        return positions[:, : self.n_nodes], velocities[:, : self.n_nodes, :3]

    def _get_unsafe_state(self, drone_states, net_pos_world, net_vel):
        """Terminate before extreme articulation motion becomes non-finite."""
        attachment_error = self.get_attachment_errors()
        virtual_edge_error = self.get_virtual_edge_errors()
        drone_linear_speed = torch.linalg.vector_norm(
            drone_states[..., 7:10], dim=-1
        )
        drone_angular_speed = torch.linalg.vector_norm(
            drone_states[..., 10:13], dim=-1
        )
        net_speed = torch.linalg.vector_norm(net_vel, dim=-1)
        local_net_pos = net_pos_world - self.envs_positions.unsqueeze(1)

        reasons = {
            "attachment_nonfinite": ~torch.isfinite(attachment_error)
            .flatten(1)
            .all(-1),
            "virtual_edge_nonfinite": ~torch.isfinite(virtual_edge_error)
            .flatten(1)
            .all(-1),
            "attachment_error": attachment_error.amax(dim=-1)
            > self.max_attachment_error,
            "virtual_edge_error": virtual_edge_error.amax(dim=-1)
            > self.max_virtual_edge_error,
            "net_speed": net_speed.amax(dim=-1) > self.max_net_speed,
            "drone_speed": drone_linear_speed.amax(dim=-1)
            > self.max_drone_speed,
            "drone_angular_speed": drone_angular_speed.amax(dim=-1)
            > self.max_drone_angular_speed,
            "net_position": local_net_pos.abs().flatten(1).amax(-1)
            > self.max_abs_position,
            "drone_position": drone_states[..., :3]
            .abs()
            .flatten(1)
            .amax(-1)
            > self.max_abs_position,
        }
        unsafe = torch.stack(tuple(reasons.values()), dim=0).any(0)
        if unsafe.any():
            self._unsafe_reason_counts = {
                name: int(mask.sum().item())
                for name, mask in reasons.items()
                if mask.any()
            }
        else:
            self._unsafe_reason_counts = {}
        return unsafe

    def _pre_sim_step(self, tensordict):
        super()._pre_sim_step(tensordict)
        node_forces, target_forces = self._compute_capture_proxy_forces()
        self.group.apply_net_forces(
            include_virtual_edges=True,
            external_node_forces=node_forces,
        )
        self.target.apply_forces(target_forces, is_global=True)

    def _compute_capture_proxy_forces(self):
        """Return symmetric target/net forces for gravity and soft retention."""
        node_pos, _ = self.group.net_nodes_view.get_world_poses(clone=False)
        node_vel = self.group.net_nodes_view.get_velocities(clone=False)[..., :3]
        target_pos, _ = self.target.get_world_poses(clone=False)
        target_vel = self.target.get_velocities(clone=False)[..., :3]
        node_forces = torch.zeros_like(node_pos)

        gravity_force = torch.zeros_like(target_pos)
        gravity_force[:, 2] = -self.target_mass * 9.81
        dynamic = (
            (self.capture_phase == RELEASED)
            | (self.capture_phase == CAPTURED)
        ).unsqueeze(-1)
        target_forces = torch.where(
            dynamic, gravity_force, torch.zeros_like(gravity_force)
        )

        captured = (self.capture_phase == CAPTURED).unsqueeze(-1)
        support_pos = node_pos[:, self.capture_node_indices].mean(dim=1)
        support_vel = node_vel[:, self.capture_node_indices].mean(dim=1)
        grid = node_pos.reshape(
            self.num_envs, self.net_rows, self.net_cols, 3
        )
        corner_00 = grid[:, 0, 0]
        corner_01 = grid[:, 0, -1]
        corner_10 = grid[:, -1, 0]
        net_normal = torch.nn.functional.normalize(
            torch.cross(corner_10 - corner_00, corner_01 - corner_00, dim=-1),
            dim=-1,
        )
        coupling_force = compute_capture_proxy_force(
            support_pos=support_pos,
            support_vel=support_vel,
            target_pos=target_pos,
            target_vel=target_vel,
            net_normal=net_normal,
            rest_offset=self.capture_rest_offset,
            stiffness=self.capture_proxy_stiffness,
            damping=self.capture_proxy_damping,
            max_force=self.capture_proxy_max_force,
        )
        coupling_force = torch.where(
            captured, coupling_force, torch.zeros_like(coupling_force)
        )
        target_forces.add_(coupling_force)
        per_node_force = -coupling_force / float(len(self.capture_node_indices))
        node_forces[:, self.capture_node_indices] = per_node_force.unsqueeze(1)
        self.last_capture_force.copy_(coupling_force)
        return node_forces, target_forces

    def _post_sim_step(self, tensordict):
        if self._should_render(0):
            self.group.update_visual_grid(self.debug_draw)
            # ``SimulationContext.step(render=True)`` rendered before the
            # tensor-backed curve points were synchronized above. Render once
            # more so the frame consumed by RenderCallback matches this exact
            # physics state rather than lagging by one control step.
            self.sim.render()

    def get_attachment_errors(self):
        """Return net-corner to rope-bottom endpoint residuals."""
        corners, world_endpoint = self.get_attachment_points()
        return torch.norm(corners - world_endpoint, dim=-1)

    def _get_connection_observation(self):
        corners, rope_endpoints = self.get_attachment_points()
        residual = torch.nan_to_num(
            corners - rope_endpoints, nan=0.0, posinf=0.0, neginf=0.0
        )
        attachment_error = torch.linalg.vector_norm(
            residual, dim=-1, keepdim=True
        )
        virtual_errors = torch.nan_to_num(
            self.get_virtual_edge_errors(), nan=0.0, posinf=0.0, neginf=0.0
        )
        virtual_edge_error = virtual_errors.amax(dim=-1, keepdim=True)
        per_tether_virtual_error = virtual_edge_error.unsqueeze(1).expand(
            -1, self.drone.n, -1
        )
        observation = torch.cat(
            [residual, attachment_error, per_tether_virtual_error], dim=-1
        )
        return (
            observation,
            attachment_error.amax(dim=1),
            virtual_edge_error,
        )

    def get_attachment_points(self):
        """Return ordered net corners and rope-bottom physical endpoints."""
        net_pos, _ = self.group.net_nodes_view.get_world_poses(clone=False)
        corner_indices = torch.tensor(
            [
                0,
                self.net_cols - 1,
                (self.net_rows - 1) * self.net_cols,
                self.net_rows * self.net_cols - 1,
            ],
            device=self.device,
        )
        corners = net_pos[:, corner_indices]
        rope_pos, rope_rot = self.group.rope_segs_view.get_world_poses(clone=False)
        bottom_pos = rope_pos[:, :, -1]
        bottom_rot = rope_rot[:, :, -1]
        endpoint_offset = self.group.rope_link_length * 0.25 + self.group.rope_link_radius
        local_endpoint = torch.zeros_like(bottom_pos)
        local_endpoint[..., 0] = endpoint_offset
        world_endpoint = bottom_pos + quat_rotate(
            bottom_rot.reshape(-1, 4), local_endpoint.reshape(-1, 3)
        ).reshape_as(bottom_pos)
        return corners, world_endpoint

    def get_virtual_edge_errors(self):
        return self.group.virtual_edge_errors()
