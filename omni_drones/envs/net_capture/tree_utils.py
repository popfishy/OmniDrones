# MIT License
#
# Copyright (c) 2026 Jiaqi Yang, University of Defense Technology

from dataclasses import dataclass
from typing import Sequence, Union

import omni.isaac.core.utils.prims as prim_utils
import omni.isaac.core.utils.stage as stage_utils
import torch
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

import omni_drones.utils.kit as kit_utils
import omni_drones.utils.scene as scene_utils
from omni_drones.robots import RobotBase
from omni_drones.robots.drone import MultirotorBase
from omni_drones.utils.torch import quat_rotate
from omni_drones.views import ArticulationView, RigidPrimView

from .config import NetCaptureCfg


@dataclass
class NetCaptureTreeCfg(NetCaptureCfg):
    """Parameters for the acyclic articulation-net fallback."""

    edge_damping: float = 0.05
    edge_stiffness: float = 0.0
    rope_damping: float = 0.05
    rope_stiffness: float = 0.0
    virtual_edge_stiffness: float = 4.0
    virtual_edge_damping: float = 0.2
    virtual_edge_max_force: float = 0.5
    attachment_stiffness: float = 20.0
    attachment_damping: float = 0.5
    attachment_max_force: float = 2.0


class NetCaptureTreeGroup(RobotBase):
    """Five-articulation NetCapture fallback with GPU spring coupling.

    The net is a 36-link articulation whose 35 direct node-to-node D6 joints
    form a comb-shaped spanning tree (all horizontal edges plus the first
    vertical column).  Direct node-to-node joints avoid the 35 extra rigid edge
    capsules used by the legacy scene.  Each drone and its 12 rope segments is
    a separate homogeneous tether articulation rooted at ``seg_11``.  The four
    tether endpoints are coupled to the net corners by equal-and-opposite GPU
    spring-damper forces; there are no cross-articulation PhysX constraints.

    The other 25 vertical grid edges are symmetric GPU spring-damper pairs.
    DebugDraw renders all 60 grid edges from the tensor state during evaluation
    without adding independent rigid bodies or authoring runtime USD changes.
    """

    independent_nodes = False

    def __init__(
        self,
        name: str = "Group",
        drone: Union[str, MultirotorBase] = "Hummingbird",
        cfg: NetCaptureTreeCfg = None,
        is_articulation: bool = True,
    ) -> None:
        super().__init__(name, cfg, is_articulation)
        if isinstance(drone, str):
            drone = MultirotorBase.REGISTRY[drone]()
        drone.is_articulation = False
        self.drone = drone

        if cfg.num_drones != 4:
            raise ValueError("NetCapture articulation tree requires four drones.")
        self.num_drones = cfg.num_drones
        self.net_rows = cfg.net_rows
        self.net_cols = cfg.net_cols
        self.n_nodes = cfg.net_rows * cfg.net_cols
        self.net_spacing = cfg.net_spacing
        self.rope_links = cfg.rope_links
        self.rope_link_length = cfg.rope_link_length
        self.rope_link_radius = cfg.rope_link_radius
        self.rope_link_mass = cfg.rope_link_mass
        self.drone_attachment_offset = tuple(cfg.drone_attachment_offset)
        self.node_mass = cfg.node_mass
        self.corner_mass = cfg.corner_mass
        self.edge_damping = cfg.edge_damping
        self.edge_stiffness = cfg.edge_stiffness
        self.rope_damping = cfg.rope_damping
        self.rope_stiffness = cfg.rope_stiffness
        self.virtual_edge_stiffness = cfg.virtual_edge_stiffness
        self.virtual_edge_damping = cfg.virtual_edge_damping
        self.virtual_edge_max_force = cfg.virtual_edge_max_force
        self.attachment_stiffness = cfg.attachment_stiffness
        self.attachment_damping = cfg.attachment_damping
        self.attachment_max_force = cfg.attachment_max_force
        self.solver_position_iteration_count = cfg.solver_position_iteration_count
        self.solver_velocity_iteration_count = cfg.solver_velocity_iteration_count

        self.num_physical_edges = self.net_rows * (self.net_cols - 1) + self.net_rows - 1
        self.num_virtual_edges = (self.net_rows - 1) * (self.net_cols - 1)

    def spawn(
        self,
        translations=(0.0, 0.0, 0.0),
        prim_paths: Sequence[str] = None,
        enable_collision: bool = False,
    ):
        translations = torch.atleast_2d(torch.as_tensor(translations, device=self.device))
        if prim_paths is None:
            prim_paths = [
                f"/World/envs/env_0/{self.name}_{i}"
                for i in range(len(translations))
            ]

        spawned = []
        for prim_path, translation in zip(prim_paths, translations):
            if prim_utils.is_prim_path_valid(prim_path):
                raise RuntimeError(f"Duplicate prim at {prim_path}.")
            group = prim_utils.create_prim(prim_path, translation=translation)
            self._create_tree_net(
                f"{prim_path}/net", enable_collision=enable_collision
            )

            corners = (
                (0, 0),
                (0, self.net_cols - 1),
                (self.net_rows - 1, 0),
                (self.net_rows - 1, self.net_cols - 1),
            )
            rope_span, rope_origin_z = self._rope_geometry()
            z_drone = rope_span - self.drone_attachment_offset[2]
            drone_positions = self._drone_positions(corners, z_drone)

            for drone_index, (row, col) in enumerate(corners):
                tether_path = f"{prim_path}/tether_{drone_index}"
                prim_utils.create_prim(tether_path)
                drone_path = f"{tether_path}/{self.drone.name.lower()}"
                drone_root = self.drone.spawn(
                    translations=[drone_positions[drone_index].tolist()],
                    prim_paths=[drone_path],
                )[0]
                drone_root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                drone_root.RemoveAPI(PhysxSchema.PhysxArticulationAPI)

                rope_translation = drone_positions[drone_index].tolist()
                rope_translation[2] = rope_origin_z
                rope_segments = scene_utils.create_rope(
                    xform_path=f"{tether_path}/rope",
                    translation=rope_translation,
                    from_prim=None,
                    to_prim=f"{drone_path}/base_link",
                    num_links=self.rope_links,
                    link_length=self.rope_link_length,
                    link_radius=self.rope_link_radius,
                    link_mass=self.rope_link_mass,
                    from_local_pos=(0.0, 0.0, 0.0),
                    to_local_pos=self.drone_attachment_offset,
                    rope_damping=self.rope_damping,
                    rope_stiffness=self.rope_stiffness,
                    color=(0.4, 0.2, 0.1),
                    enable_collision=False,
                    exclude_from_articulation=False,
                    joint_name_prefix="rope",
                )
                rope_root = rope_segments[-1]
                UsdPhysics.ArticulationRootAPI.Apply(rope_root)
                PhysxSchema.PhysxArticulationAPI.Apply(rope_root)
                kit_utils.set_articulation_properties(
                    rope_root.GetPath(),
                    enable_self_collisions=False,
                    solver_position_iteration_count=self.solver_position_iteration_count,
                    solver_velocity_iteration_count=self.solver_velocity_iteration_count,
                )

            kit_utils.set_nested_rigid_body_properties(
                prim_path,
                solver_position_iteration_count=self.solver_position_iteration_count,
                solver_velocity_iteration_count=self.solver_velocity_iteration_count,
            )
            spawned.append(group)

        self.n += len(translations) * self.num_drones
        return spawned

    def initialize(self, prim_paths_expr: str = None, track_contact_forces: bool = False):
        if prim_paths_expr is None:
            prim_paths_expr = f"/World/envs/.*/{self.name}_.*"
        self.prim_paths_expr = prim_paths_expr
        drone_root_expr = f"{prim_paths_expr}/tether_*/{self.drone.name.lower()}"
        tether_root_expr = (
            f"{prim_paths_expr}/tether_*/rope/seg_{self.rope_links - 1}"
        )
        super().initialize(tether_root_expr)

        self.drone.initialize(
            drone_root_expr,
            track_contact_forces=track_contact_forces,
            # These base links belong to the tether articulations. The generic
            # RigidPrimView.post_reset() writes poses and velocities and is only
            # valid for independent rigid bodies, not non-root links.
            post_reset=False,
        )
        self.drone.articulation = self

        if not self.independent_nodes:
            self.net_articulation_view = ArticulationView(
                f"{prim_paths_expr}/net/node_0_0",
                name="net_capture_tree_articulation",
                reset_xform_properties=False,
                shape=(-1, 1),
            )
            self.net_articulation_view.initialize()
            self.net_articulation_view.post_reset()

        self.net_nodes_view = RigidPrimView(
            f"{prim_paths_expr}/net/node_*",
            reset_xform_properties=False,
            prepare_contact_sensors=not getattr(self,'sensors_prepared',False),
            track_contact_forces=track_contact_forces,
            shape=(-1, self.n_nodes),
        )
        self.net_nodes_view.initialize()
        self.rope_segs_view = RigidPrimView(
            f"{prim_paths_expr}/tether_*/rope/seg_*",
            reset_xform_properties=False,
            prepare_contact_sensors=not getattr(self,'sensors_prepared',False),
            shape=(-1, self.num_drones, self.rope_links),
        )
        self.rope_segs_view.initialize()
        self.rope_ends_view = RigidPrimView(
            f"{prim_paths_expr}/tether_*/rope/seg_{self.rope_links - 1}",
            reset_xform_properties=False,
            prepare_contact_sensors=not getattr(self,'sensors_prepared',False),
            shape=(-1, self.num_drones),
        )
        self.rope_ends_view.initialize()

        virtual_pairs = [
            (row * self.net_cols + col, (row + 1) * self.net_cols + col)
            for row in range(self.net_rows - 1)
            for col in range(1, self.net_cols)
        ]
        pair_tensor = torch.tensor(
            virtual_pairs, dtype=torch.long, device=self.device
        )
        self.virtual_edge_i = pair_tensor[:, 0]
        self.virtual_edge_j = pair_tensor[:, 1]

        visual_pairs = []
        for row in range(self.net_rows):
            for col in range(self.net_cols - 1):
                visual_pairs.append(
                    (row * self.net_cols + col, row * self.net_cols + col + 1)
                )
        for row in range(self.net_rows - 1):
            for col in range(self.net_cols):
                visual_pairs.append(
                    (row * self.net_cols + col, (row + 1) * self.net_cols + col)
                )
        self.visual_edge_indices = torch.tensor(
            visual_pairs, dtype=torch.long, device=self.device
        ).reshape(-1)
        self.corner_indices = torch.tensor(
            [
                0,
                self.net_cols - 1,
                (self.net_rows - 1) * self.net_cols,
                self.n_nodes - 1,
            ],
            dtype=torch.long,
            device=self.device,
        )

    def apply_action(self, actions: torch.Tensor) -> torch.Tensor:
        return self.drone.apply_action(actions)

    def edge_force(self, distance, relative_speed):
        return (
            self.virtual_edge_stiffness * (distance - self.net_spacing)
            + self.virtual_edge_damping * relative_speed
        ).clamp(-self.virtual_edge_max_force, self.virtual_edge_max_force)

    def apply_net_forces(
        self,
        include_virtual_edges: bool = True,
        external_node_forces: torch.Tensor = None,
    ):
        """Apply loop-closure and tether-to-net coupling spring forces."""
        positions, _ = self.net_nodes_view.get_world_poses(clone=False)
        velocities = self.net_nodes_view.get_velocities(clone=False)[..., :3]
        valid_net = (
            torch.isfinite(positions).flatten(1).all(-1)
            & torch.isfinite(velocities).flatten(1).all(-1)
        )
        positions = torch.nan_to_num(positions, nan=0.0, posinf=0.0, neginf=0.0)
        velocities = torch.nan_to_num(velocities, nan=0.0, posinf=0.0, neginf=0.0)
        forces = torch.zeros_like(positions)
        if include_virtual_edges:
            p0 = positions[:, self.virtual_edge_i]
            p1 = positions[:, self.virtual_edge_j]
            delta = p1 - p0
            distance = delta.norm(dim=-1).clamp_min(1.0e-6)
            direction = delta / distance.unsqueeze(-1)
            relative_speed = (
                (
                    velocities[:, self.virtual_edge_j]
                    - velocities[:, self.virtual_edge_i]
                )
                * direction
            ).sum(dim=-1)
            magnitude = self.edge_force(distance, relative_speed)
            pair_forces = magnitude.unsqueeze(-1) * direction
            if getattr(self, 'record_dynamics', False):
                self.virtual_force = magnitude
            forces.index_add_(1, self.virtual_edge_i, pair_forces)
            forces.index_add_(1, self.virtual_edge_j, -pair_forces)

        rope_pos, rope_rot = self.rope_ends_view.get_world_poses(clone=False)
        twist = self.rope_ends_view.get_velocities(clone=False)
        rope_vel = twist[..., :3]
        valid_rope = (
            torch.isfinite(rope_pos).flatten(1).all(-1)
            & torch.isfinite(rope_rot).flatten(1).all(-1)
            & torch.isfinite(rope_vel).flatten(1).all(-1)
        )
        valid_env = valid_net & valid_rope
        rope_pos = torch.nan_to_num(rope_pos, nan=0.0, posinf=0.0, neginf=0.0)
        rope_rot = torch.nan_to_num(rope_rot, nan=0.0, posinf=0.0, neginf=0.0)
        rope_vel = torch.nan_to_num(rope_vel, nan=0.0, posinf=0.0, neginf=0.0)
        local_endpoint = torch.zeros_like(rope_pos)
        local_endpoint[..., 0] = (
            self.rope_link_length * 0.25 + self.rope_link_radius
        )
        rope_endpoints = rope_pos + quat_rotate(
            rope_rot.reshape(-1, 4), local_endpoint.reshape(-1, 3)
        ).reshape_as(rope_pos)
        corner_pos = positions[:, self.corner_indices]
        corner_vel = velocities[:, self.corner_indices]
        if getattr(self, 'record_dynamics', False) or getattr(self, 'use_tip_velocity', False):
            arm = rope_endpoints - rope_pos
            tip_velocity = rope_vel + torch.cross(twist[..., 3:], arm, dim=-1)
            if getattr(self, 'record_dynamics', False):
                self.tip_state = torch.cat((rope_endpoints, rope_vel, tip_velocity, corner_vel), dim=-1)
            if getattr(self, 'use_tip_velocity', False):
                rope_vel = tip_velocity
        if getattr(self, 'fixture', None) is not None:
            rope_endpoints, rope_vel = self.fixture
        coupling_force = (
            self.attachment_stiffness * (corner_pos - rope_endpoints)
            + self.attachment_damping * (corner_vel - rope_vel)
        )
        coupling_norm = coupling_force.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
        if getattr(self, 'record_peak_load', False):
            self.raw_corner_force = coupling_norm[..., 0]
            self.edge_error = (distance - self.net_spacing).abs().amax(1)
        if getattr(self, 'collect_coupling_load', False):
            self.last_coupling_saturated = (coupling_norm[..., 0] >= self.attachment_max_force) & valid_env[:, None]
            self.last_coupling_magnitude = coupling_force.norm(dim=-1).clamp(max=self.attachment_max_force)
            self.last_coupling_magnitude.masked_fill_(~valid_env[:, None], 0)
        coupling_force = coupling_force * torch.clamp(
            self.attachment_max_force / coupling_norm, max=1.0
        )
        if getattr(self, 'record_dynamics', False):
            self.coupling_force = coupling_force
            self.relative_tip = corner_pos - rope_endpoints
        forces[~valid_env] = 0.0
        coupling_force[~valid_env] = 0.0
        rope_endpoints[~valid_env] = 0.0
        forces.index_add_(1, self.corner_indices, -coupling_force)
        if external_node_forces is not None:
            if external_node_forces.shape != forces.shape:
                raise ValueError(
                    "external_node_forces must match net-node shape "
                    f"{tuple(forces.shape)}, got "
                    f"{tuple(external_node_forces.shape)}"
                )
            external_node_forces = torch.nan_to_num(
                external_node_forces, nan=0.0, posinf=0.0, neginf=0.0
            )
            external_node_forces[~valid_env] = 0.0
            forces.add_(external_node_forces)
        self.net_nodes_view.apply_forces(forces.reshape(-1, 3), is_global=True)
        if getattr(self, 'fixture', None) is not None:
            return
        self.rope_ends_view.apply_forces_and_torques_at_pos(
            forces=coupling_force.reshape(-1, 3),
            positions=rope_endpoints.reshape(-1, 3),
            is_global=True,
        )

    def apply_virtual_edge_forces(self):
        """Backward-compatible wrapper used by older diagnostic calls."""
        self.apply_net_forces(include_virtual_edges=True)

    def virtual_edge_errors(self):
        positions, _ = self.net_nodes_view.get_world_poses(clone=False)
        distances = (
            positions[:, self.virtual_edge_j] - positions[:, self.virtual_edge_i]
        ).norm(dim=-1)
        return (distances - self.net_spacing).abs()

    def update_visual_grid(self, debug_draw):
        """Draw the 60-edge grid without authoring runtime USD changes."""
        positions, _ = self.net_nodes_view.get_world_poses(clone=False)
        pairs = self.visual_edge_indices.reshape(-1, 2)
        starts = positions[:, pairs[:, 0]].reshape(-1, 3)
        ends = positions[:, pairs[:, 1]].reshape(-1, 3)
        debug_draw.clear()
        debug_draw.segments(starts, ends, size=2.0)

    def _reset_idx(self, env_ids: torch.Tensor):
        self.drone._reset_idx(env_ids)
        return env_ids

    def get_state(self):
        raise NotImplementedError

    def _rope_geometry(self):
        center_spacing = self.rope_link_length * 0.75
        endpoint_offset = self.rope_link_length * 0.25 + self.rope_link_radius
        rope_span = (self.rope_links - 1) * center_spacing + 2.0 * endpoint_offset
        rope_origin_z = (self.rope_links - 1) * center_spacing + endpoint_offset
        return rope_span, rope_origin_z

    def _drone_positions(self, corners, z_drone):
        x_offset = -(self.net_cols - 1) * self.net_spacing / 2.0
        y_offset = (self.net_rows - 1) * self.net_spacing / 2.0
        return torch.tensor(
            [
                (
                    x_offset + col * self.net_spacing,
                    y_offset - row * self.net_spacing,
                    z_drone,
                )
                for row, col in corners
            ],
            device=self.device,
        )

    def _create_tree_net(self, path: str, enable_collision: bool):
        stage = stage_utils.get_current_stage()
        net = UsdGeom.Xform.Define(stage, path)
        net.AddTranslateOp().Set(Gf.Vec3f(0.0))
        UsdGeom.Scope.Define(stage, f"{path}/joints")

        x_offset = -(self.net_cols - 1) * self.net_spacing / 2.0
        y_offset = (self.net_rows - 1) * self.net_spacing / 2.0
        nodes = []
        for row in range(self.net_rows):
            node_row = []
            for col in range(self.net_cols):
                point = Gf.Vec3f(
                    x_offset + col * self.net_spacing,
                    y_offset - row * self.net_spacing,
                    0.0,
                )
                node = UsdGeom.Sphere.Define(stage, f"{path}/node_{row}_{col}")
                node.CreateRadiusAttr(0.02)
                node.AddTranslateOp().Set(point)
                node.AddOrientOp().Set(Gf.Quatf(1.0))
                node.CreateDisplayColorAttr().Set([(0.3, 0.3, 0.3)])
                prim = node.GetPrim()
                is_corner = row in (0, self.net_rows - 1) and col in (
                    0,
                    self.net_cols - 1,
                )
                UsdPhysics.RigidBodyAPI.Apply(prim)
                UsdPhysics.CollisionAPI.Apply(prim)
                collision_api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                collision_api.CreateRestOffsetAttr().Set(0.0)
                collision_api.CreateContactOffsetAttr().Set(0.02)
                UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(
                    self.corner_mass if is_corner else self.node_mass
                )
                prim.GetAttribute("physics:collisionEnabled").Set(
                    enable_collision and is_corner
                )
                node_row.append(prim)
            nodes.append(node_row)

        if self.independent_nodes:
            return
        half = self.net_spacing / 2.0
        for row in range(self.net_rows):
            for col in range(self.net_cols - 1):
                joint = scene_utils._create_d6_joint(
                    stage,
                    f"{path}/joints/net_h_{row}_{col}",
                    nodes[row][col],
                    nodes[row][col + 1],
                )
                joint.GetAttribute("physics:localPos0").Set(
                    Gf.Vec3f(half, 0.0, 0.0)
                )
                joint.GetAttribute("physics:localPos1").Set(
                    Gf.Vec3f(-half, 0.0, 0.0)
                )
                self._configure_direct_joint(joint, ("rotY", "rotZ"))
        for row in range(self.net_rows - 1):
            joint = scene_utils._create_d6_joint(
                stage,
                f"{path}/joints/net_v_{row}_0",
                nodes[row][0],
                nodes[row + 1][0],
            )
            joint.GetAttribute("physics:localPos0").Set(
                Gf.Vec3f(0.0, -half, 0.0)
            )
            joint.GetAttribute("physics:localPos1").Set(
                Gf.Vec3f(0.0, half, 0.0)
            )
            self._configure_direct_joint(joint, ("rotX", "rotZ"))

        net_root = nodes[0][0]
        UsdPhysics.ArticulationRootAPI.Apply(net_root)
        PhysxSchema.PhysxArticulationAPI.Apply(net_root)
        kit_utils.set_articulation_properties(
            net_root.GetPath(),
            enable_self_collisions=False,
            solver_position_iteration_count=self.solver_position_iteration_count,
            solver_velocity_iteration_count=self.solver_velocity_iteration_count,
        )

    def _configure_direct_joint(self, joint: Usd.Prim, bending_dofs):
        for dof in bending_dofs:
            joint.GetAttribute(f"limit:{dof}:physics:low").Set(-110.0)
            joint.GetAttribute(f"limit:{dof}:physics:high").Set(110.0)
            UsdPhysics.DriveAPI.Apply(joint, dof)
            joint.GetAttribute(f"drive:{dof}:physics:damping").Set(
                self.edge_damping
            )
            joint.GetAttribute(f"drive:{dof}:physics:stiffness").Set(
                self.edge_stiffness
            )
