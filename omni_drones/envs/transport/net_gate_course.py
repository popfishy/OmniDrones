"""Indoor multi-gate transport with an optional fixed cargo sphere."""

import logging
from pathlib import Path

import omni.usd
import torch
from pxr import Gf, UsdGeom, UsdPhysics

from omni_drones.robots.robot import ASSET_PATH
from omni_drones.utils.torch import quat_axis

from .gate_geometry import gate_sweep
from .net_gate import NetGate


class NetGateCourse(NetGate):
    _observation_size = 40
    _extra_stats = ("passed_gates", "failed_gate", "gate_1", "gate_2", "gate_3")

    def __init__(self, cfg, headless):
        task = cfg.task
        self.num_gates = len(task.gates)
        if self.num_gates not in (2, 3):
            raise ValueError("NetGateCourse uses two or three gates")
        positions = [task.start_x, *(gate[0] for gate in task.gates), task.finish_x]
        if any(a >= b for a, b in zip(positions, positions[1:])):
            raise ValueError("Start, gates and finish must be ordered along x")
        self.cargo_node = 14  # node_2_2, one of the four central net nodes
        self.cargo_mass = float(task.payload_mass)
        self.cargo_radius = float(task.payload_radius)
        self.cargo_offset = self.cargo_radius + 0.02
        if self.cargo_mass < 0 or self.cargo_radius <= 0:
            raise ValueError("Payload mass must be nonnegative and radius must be positive")
        super().__init__(cfg, headless)
        self.gates = torch.tensor(task.gates, dtype=torch.float32, device=self.device)
        self.gate_offsets = torch.nn.functional.pad(self.gates, (0, 1))[None, :, None, :]
        self.gate_numbers = torch.arange(self.num_gates, device=self.device)[None, :]
        self.next_gate = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.failed_gate = torch.zeros_like(self.next_gate)
        self.field_half = self.gates.new_tensor(task.field_size) / 2
        self.load_acceleration[..., 2] += (
            abs(cfg.sim.gravity[2]) * self.cargo_mass / (4 * self.controller.mass)
        )
        if self.cargo_mass:
            self.group.virtual_edge_stiffness = float(task.payload_edge_stiffness)
            self.group.virtual_edge_damping = float(task.payload_edge_damping)
            self.group.virtual_edge_max_force = float(task.payload_edge_max_force)
        logging.info(
            "Course: %s m; gates %s; cargo %.3f kg",
            list(task.field_size),
            self.gates.tolist(),
            self.cargo_mass,
        )

    def _design_scene(self):
        super()._design_scene()
        stage = omni.usd.get_context().get_stage()
        path = self.template_env_ns + "/Gate"
        length, width = self.cfg.task.field_size
        scaling = {
            "Floor": ((0, 0, -0.05), (length, width, 0.10)),
            "XNegativeLine": ((-length / 2 + 0.03, 0, 0.005), (0.06, width, 0.01)),
            "XPositiveLine": ((length / 2 - 0.03, 0, 0.005), (0.06, width, 0.01)),
            "YNegativeLine": ((0, -width / 2 + 0.03, 0.005), (length - 0.12, 0.06, 0.01)),
            "YPositiveLine": ((0, width / 2 - 0.03, 0.005), (length - 0.12, 0.06, 0.01)),
        }
        for name, (translation, scale) in scaling.items():
            translate_op, scale_op = UsdGeom.Cube.Get(stage, f"{path}/{name}").GetOrderedXformOps()
            translate_op.Set(Gf.Vec3d(*translation))
            scale_op.Set(Gf.Vec3f(*scale))
        for index, (x, y) in enumerate(self.cfg.task.gates):
            for side, shift in enumerate(self._post_offsets(index), start=1):
                name = f"Post{side}" if index == 0 else f"Gate{index + 1}Post{side}"
                post = UsdGeom.Cylinder.Define(stage, f"{path}/{name}")
                if index:
                    post.GetPrim().GetReferences().AddReference(
                        str(Path(ASSET_PATH) / "usd/net_gate.usda"), f"/World/Post{side}"
                    )
                post.GetOrderedXformOps()[0].Set(Gf.Vec3d(x, y + shift, self.post_height / 2))
        first_y = float(self.cfg.task.gates[0][1])
        last_y = float(self.cfg.task.gates[-1][1])
        for name, x, y in (
            ("Start", self.cfg.task.start_x, first_y),
            ("Finish", self.cfg.task.finish_x, last_y),
        ):
            UsdGeom.Cube.Get(stage, f"{path}/{name}").GetOrderedXformOps()[0].Set((x, y, 0.006))
        self._mount_cargo(stage, f"{self.template_env_ns}/{self.group.name}_0")

    def _post_offsets(self, index):
        return self.post_centers_y

    def _post_clone(self):
        super()._post_clone()
        stage = omni.usd.get_context().get_stage()
        for path in self.envs_prim_paths[1:]:
            self._mount_cargo(stage, f"{path}/{self.group.name}_1")

    def _mount_cargo(self, stage, group_path):
        if not self.cargo_mass:
            return
        node = stage.GetPrimAtPath(f"{group_path}/net/node_2_2")
        ball = UsdGeom.Sphere.Define(stage, f"{node.GetPath()}/Cargo")
        ball.CreateRadiusAttr(self.cargo_radius)
        ball.AddTranslateOp().Set(Gf.Vec3d(0, 0, self.cargo_offset))
        ball.CreateDisplayColorAttr([(0.98, 0.45, 0.12)])
        # Rigidly merge the sphere's mass, COM and inertia into the carrying node.
        mass_api = UsdPhysics.MassAPI(node)
        node_mass = mass_api.GetMassAttr().Get()
        total_mass = node_mass + self.cargo_mass
        center = self.cargo_offset * self.cargo_mass / total_mass
        axial = 0.4 * (node_mass * 0.02**2 + self.cargo_mass * self.cargo_radius**2)
        transverse = (
            axial + node_mass * center**2 + self.cargo_mass * (self.cargo_offset - center) ** 2
        )
        mass_api.GetMassAttr().Set(total_mass)
        mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(0, 0, center))
        mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(transverse, transverse, axial))

    def _sample_starts(self, env_ids):
        starts = super()._sample_starts(env_ids)
        if self.fixed_starts is None:
            starts[:, 1] += self.gates[0, 1]
        return starts

    def _reset_idx(self, env_ids):
        self.next_gate[env_ids] = 0
        self.failed_gate[env_ids] = 0
        super()._reset_idx(env_ids)

    def _reference_velocity(self):
        gain = self.cfg.task.lateral_reference_gain
        # Blend between gate centers only after the assembly is beyond the previous gate.
        x = self.command_position[..., 0].mean(1)
        guide_y = self.gates[0, 1].expand_as(x)
        for first, second in zip(self.gates[:-1], self.gates[1:]):
            fraction = ((x - first[0] - 2.1) / (second[0] - first[0] - 4.6)).clamp(0, 1)
            guide_y = guide_y + fraction * (second[1] - first[1])
        vy = (gain * (guide_y - self.command_position[..., 1].mean(1))).clamp(-1.55, 1.55)
        return torch.stack(
            (torch.full_like(vy, self.cfg.task.forward_speed), vy, torch.zeros_like(vy)), -1
        )[:, None, :]

    def _link_poses(self):
        nodes, node_rot, ropes, rope_rot = super()._link_poses()
        if self.cargo_mass:
            rotation = node_rot[:, self.cargo_node]
            self.cargo_pos = (
                nodes[:, self.cargo_node] + quat_axis(rotation, axis=2) * self.cargo_offset
            )
        return nodes, node_rot, ropes, rope_rot

    def _bounds(self, drones, nodes, ropes, rope_rot):
        lower, upper = super()._bounds(drones, nodes, ropes, rope_rot)
        if self.cargo_mass:
            location = self.cargo_pos[:, None, :]
            lower = torch.cat((lower, location - self.cargo_radius), dim=1)
            upper = torch.cat((upper, location + self.cargo_radius), dim=1)
        return lower, upper

    def _update_gate_progress(self):
        contact, invalid, behind, intersects = self._sweep_gates()
        expected = self.next_gate[:, None]
        invalid |= intersects & (self.gate_numbers != expected)
        # Full bounds can skip a plane only after a discontinuous state change.
        invalid |= behind & (self.gate_numbers > expected)
        active = ~self.reset_pending & ~self.contact & ~self.invalid
        hit = contact.any(1)
        failed = hit | invalid.any(1)
        first_failure = torch.where(hit[:, None], contact, invalid).long().argmax(1) + 1
        self.failed_gate = torch.where(active & failed, first_failure, self.failed_gate)
        self.contact |= active & hit
        self.invalid |= active & failed & ~hit
        complete = (behind & (self.gate_numbers == expected)).any(1)
        self.next_gate += (active & complete & ~failed).long()
        self.fully_behind = (self.next_gate == self.num_gates) & behind[:, -1]

    def _sweep_gates(self):
        return gate_sweep(
            self.previous_min[:, None] - self.gate_offsets,
            self.previous_max[:, None] - self.gate_offsets,
            self.current_min[:, None] - self.gate_offsets,
            self.current_max[:, None] - self.gate_offsets,
            self.post_y,
            self.post_radius,
            self.post_height,
        )

    def _shared_observation(self):
        next_position = self.gates[self.next_gate.clamp(max=self.num_gates - 1)]
        gate_relative = (next_position - self.net_center[:, :2]) / 5
        gate_number = self.next_gate[:, None] / self.num_gates
        return torch.cat((super()._shared_observation(), gate_relative, gate_number), dim=-1)

    def _out_of_bounds(self):
        return (
            (self.current_min[..., 2].amin(-1) <= 0.2)
            | (self.current_max[..., 2].amax(-1) > 8)
            | (self.current_min[..., :2].amin(dim=1) < -self.field_half).any(-1)
            | (self.current_max[..., :2].amax(dim=1) > self.field_half).any(-1)
        )

    def _lateral_error(self, net_y):
        return net_y - self.command_position[..., 1].mean(1)

    def _compute_reward_and_done(self):
        for index in range(1, 4):
            self.stats[f"gate_{index}"][:, 0] = self.next_gate >= index
        self.stats["passed_gates"][:, 0] = self.next_gate
        result = super()._compute_reward_and_done()
        failures = result["stats", "failure"][:, 0].bool()
        gate = torch.where(
            self.failed_gate > 0, self.failed_gate, (self.next_gate + 1).clamp(max=self.num_gates)
        )
        result["stats", "failed_gate"][:, 0] = torch.where(failures, gate, 0)
        return result
