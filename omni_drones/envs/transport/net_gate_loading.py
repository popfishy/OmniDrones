"""Two-gate transport with a scheduled, stationary loading fixture."""

import math

import omni.usd
import torch
import torch.nn.functional as F
from pxr import Gf, UsdGeom, UsdPhysics

from omni_drones.views import RigidPrimView

from .gate_geometry import gate_sweep
from .net_gate_course import NetGateCourse


class NetGateLoading(NetGateCourse):
    _observation_size = 44
    loading_metrics = (
        "released",
        "loaded",
        "retained",
        "settled",
        "missed",
        "dropped",
        "slow",
        "load_speed",
        "load_offset",
        "recovery_s",
        "wide_clearance",
        "peak_penetration",
        "peak_support",
        "release_x",
        "release_net_z",
        "release_step",
        "premature_release",
        "unsettled",
    )
    _extra_stats = (*NetGateCourse._extra_stats, *loading_metrics)

    def __init__(self, cfg, headless):
        self.station = cfg.task.station
        self.width_values = tuple(cfg.task.gate_widths)
        if len(self.width_values) != 2 or min(self.width_values) <= 0:
            raise ValueError("Two positive gate widths are required")
        super().__init__(cfg, headless)
        self.ball_mass = 0.04
        self.ball_radius = 0.13
        self.ball = RigidPrimView(
            "/World/envs/env_.*/LoadingStation/Ball", reset_xform_properties=False
        )
        self.ball.initialize()
        self.ball_initial, self.ball_rotation = self.ball.get_world_poses()
        self.ball_position = self.ball_initial - self.envs_positions
        self.previous_ball = self.ball_position.clone()
        self.ball_velocity = torch.zeros_like(self.ball_position)
        self.gravity = abs(cfg.sim.gravity[2])
        self.anchor = self.ball_initial.clone()
        self.anchor[:, 2] += (
            self.station.cable_length + self.ball_mass * self.gravity / self.station.cable_stiffness
        )
        self.release_index = math.ceil(self.station.release_seconds / self.dt)
        self.posts = self.gates.new_tensor([self._post_offsets(i) for i in range(2)])[None, :, None]
        self.released = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.loaded_at = torch.zeros_like(self.next_gate)
        self.settled_at = torch.zeros_like(self.next_gate)
        self.load_hold = torch.zeros_like(self.next_gate)
        self.settle_hold = torch.zeros_like(self.next_gate)
        self.last_support_step = torch.zeros_like(self.next_gate)
        self.load_speed = torch.zeros_like(self.next_gate, dtype=torch.float32)
        self.load_offset = torch.zeros_like(self.load_speed)
        self.release_x = torch.zeros_like(self.load_speed)
        self.release_net_z = torch.zeros_like(self.load_speed)
        self.actual_release_step = torch.zeros_like(self.next_gate)
        self.premature_release = torch.zeros_like(self.released)
        self.wide_clearance = torch.full_like(self.load_speed, float("inf"))
        self.peak_support = torch.zeros_like(self.load_speed)
        self.peak_penetration = torch.zeros_like(self.load_speed)
        self.support_force = torch.zeros_like(self.ball_position)
        self.reaction = torch.zeros(self.num_envs, self.group.n_nodes, 3, device=self.device)
        self.cable_force = torch.zeros_like(self.ball_position)
        self.separation = torch.zeros_like(self.load_speed)
        self.supporting = torch.zeros_like(self.released)
        self.relative_speed = torch.zeros_like(self.load_speed)
        self.forward_speed = torch.zeros_like(self.load_speed)
        self.patch_size = self.gates.new_tensor([0.55, 0.36])
        # The last bound represents the ball only after release; before release
        # it duplicates an aircraft so the station is outside the swept assembly.
        self.previous_min = torch.cat((self.previous_min, self.previous_min[:, :1]), dim=1)
        self.previous_max = torch.cat((self.previous_max, self.previous_max[:, :1]), dim=1)
        self.group.virtual_edge_stiffness = cfg.task.payload_edge_stiffness
        self.group.virtual_edge_damping = cfg.task.payload_edge_damping
        self.group.virtual_edge_max_force = cfg.task.payload_edge_max_force

    def _design_scene(self):
        super()._design_scene()
        stage = omni.usd.get_context().get_stage()
        path = self.template_env_ns + "/LoadingStation"
        fixture = UsdGeom.Xform.Define(stage, path)
        fixture.AddTranslateOp().Set((self.station.ball_x, 0, self.station.ball_z))
        ball = UsdGeom.Sphere.Define(stage, path + "/Ball")
        ball.CreateRadiusAttr(0.13)
        ball.CreateDisplayColorAttr([(1.0, 0.40, 0.08)])
        UsdPhysics.RigidBodyAPI.Apply(ball.GetPrim())
        UsdPhysics.MassAPI.Apply(ball.GetPrim()).CreateMassAttr(0.04)
        cable = UsdGeom.Cylinder.Define(stage, path + "/Cable")
        cable.CreateRadiusAttr(0.006)
        cable.CreateHeightAttr(self.station.cable_length)
        cable.AddTranslateOp().Set((0, 0, self.station.cable_length / 2))
        cable.CreateDisplayColorAttr([(0.85, 0.85, 0.3)])

    def _post_offsets(self, index):
        half = self.width_values[index] / 2 + self.post_radius
        return -half, half

    @property
    def evaluation_steps(self):
        return self.max_episode_length

    def _reset_idx(self, env_ids):
        self.ball.set_world_poses(self.ball_initial[env_ids], self.ball_rotation[env_ids], env_ids)
        self.ball.set_velocities(torch.zeros_like(self.ball.get_velocities()[env_ids]), env_ids)
        for value in (
            self.released,
            self.loaded_at,
            self.settled_at,
            self.load_hold,
            self.settle_hold,
            self.last_support_step,
            self.load_speed,
            self.load_offset,
            self.release_x,
            self.release_net_z,
            self.actual_release_step,
            self.premature_release,
            self.peak_support,
            self.peak_penetration,
        ):
            value[env_ids] = 0
        self.wide_clearance[env_ids] = float("inf")
        self._cable_visibility(env_ids, visible=True)
        super()._reset_idx(env_ids)

    def _cable_visibility(self, env_ids, visible):
        if not self.cfg.get("record_video", False):
            return
        stage = omni.usd.get_context().get_stage()
        for index in env_ids.tolist():
            cable = UsdGeom.Imageable(
                stage.GetPrimAtPath(self.envs_prim_paths[index] + "/LoadingStation/Cable")
            )
            cable.MakeVisible() if visible else cable.MakeInvisible()

    def _pre_sim_step(self, tensordict):
        due = ~self.released & (self.progress_buf >= self.release_index)
        self.actual_release_step = torch.where(
            due, self.progress_buf.long(), self.actual_release_step
        )
        self.premature_release |= due & (self.next_gate == 0)
        self.load_speed = torch.where(due, self.forward_speed, self.load_speed)
        self.load_offset = torch.where(due, self.net_center[:, 1].abs(), self.load_offset)
        self.release_x = torch.where(due, self.net_center[:, 0], self.release_x)
        self.release_net_z = torch.where(due, self.net_center[:, 2], self.release_net_z)
        self.released |= due
        if self.cfg.get("record_video", False):
            self._cable_visibility(due.nonzero().flatten(), visible=False)
        super()._pre_sim_step(tensordict)

    def _reference_velocity(self):
        # A station clock sets the forward timetable. Correct tracking of the
        # prescribed lane is useful under small variations of the starting pose.
        t = (self.progress_buf + 1) * self.dt
        ramp = 1.6
        speed = self.cfg.task.forward_speed
        ramp_seconds = speed / ramp
        distance = (
            speed * t
            - 0.5 * speed * ramp_seconds
            + 0.5 * ramp * (ramp_seconds - t).clamp_min(0).square()
        )
        centre = self.command_position.mean(1)
        vx = (speed + 1.6 * (self.cfg.task.start_x + distance - centre[:, 0])).clamp(0.55, 1.25)
        vy = (-1.8 * centre[:, 1]).clamp(-0.50, 0.50)
        # Rise after the complete assembly clears the first gate, then hold the
        # civil loading lane through the second gate.
        climb = ((centre[:, 0] - self.gates[0, 0] - 1.9) / 3.0).clamp(0, 1)
        height = self.hover_position[..., 2].mean(1) + self.station.climb_m * climb.square() * (
            3 - 2 * climb
        )
        vz = (1.9 * (height - centre[:, 2])).clamp(-0.4, 0.4)
        return torch.stack((vx, vy, vz), dim=-1)[:, None]

    def _formation_offsets(self):
        x = self.command_position[..., 0].mean(1)
        compact = 1 - ((x - self.gates[0, 0] - 1.8) / 3.5).clamp(0, 1)
        target = self.formation.clone()
        target[..., 1] *= (1 - (1 - self.station.compressed_scale) * compact)[:, None]
        return target

    def _apply_payload_forces(self):
        world_ball, _ = self.ball.get_world_poses()
        velocity, angular_velocity = self.ball.get_velocities().split(3, dim=-1)
        cable = self.anchor - world_ball
        length = cable.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        direction = cable / length
        tension = (
            self.station.cable_stiffness * (length - self.station.cable_length)
            - self.station.cable_damping * (velocity * direction).sum(1, keepdim=True)
        ).clamp_min(0)
        self.cable_force = direction * tension * (~self.released)[:, None]

        nodes, _ = self.group.net_nodes_view.get_world_poses(clone=False)
        velocities = self.group.net_nodes_view.get_velocities(clone=False)[..., :3]
        # Smooth compliant contact over the central moving patch of the net.
        # The patch follows the sagged net and has a bounded convex rim. It can
        # push the sphere and dissipate sliding, but cannot pull or attach it.
        nodes = nodes.reshape(-1, 6, 6, 3)[:, 1:5, 1:5].reshape(-1, 16, 3)
        velocities = velocities.reshape(-1, 6, 6, 3)[:, 1:5, 1:5].reshape(-1, 16, 3)
        center = nodes.mean(1)
        relative = world_ball - center
        planar = relative[:, :2]
        radial = planar / self.patch_size
        inside = (radial.square().sum(1) < 1) & self.released
        curvature = 0.8
        surface_height = center[:, 2] + curvature * planar.square().sum(1)
        normal = F.normalize(
            torch.column_stack((-2 * curvature * planar, torch.ones_like(surface_height))), dim=-1
        )
        self.separation = (world_ball[:, 2] - surface_height) * normal[:, 2]
        penetration = (self.ball_radius - self.separation).clamp_min(0)
        weights = torch.softmax(
            -35 * (nodes[..., :2] - world_ball[:, None, :2]).square().sum(-1), dim=1
        )
        patch_velocity = (velocities * weights[..., None]).sum(1)
        slip = patch_velocity - velocity
        normal_speed = (slip * normal).sum(1)
        magnitude = (
            self.station.contact_stiffness * penetration
            + self.station.contact_damping * normal_speed
        ).clamp(0, 2.0)
        magnitude *= inside & (self.separation > -0.02) & (penetration > 0)
        tangent = slip - normal_speed[:, None] * normal
        arm = -self.ball_radius * normal
        surface_slip = tangent - torch.cross(angular_velocity, arm, dim=1)
        friction = (
            surface_slip
            * (self.station.friction * magnitude / surface_slip.norm(dim=1).clamp_min(0.4))[:, None]
        )
        self.support_force = (normal * magnitude[:, None] + friction).nan_to_num()
        self.reaction.zero_()
        self.reaction.view(-1, 6, 6, 3)[:, 1:5, 1:5] = -(
            weights[..., None] * self.support_force[:, None]
        ).reshape(-1, 4, 4, 3)
        self.ball.apply_forces_and_torques_at_pos(
            forces=self.support_force + self.cable_force,
            torques=torch.cross(arm, friction, dim=1).nan_to_num(),
            is_global=True,
        )
        self.group.apply_net_forces(external_node_forces=self.reaction)
        self.peak_support = torch.maximum(self.peak_support, self.support_force[:, 2])
        self.peak_penetration = torch.maximum(self.peak_penetration, penetration * (magnitude > 0))
        self.supporting = (magnitude > 0.08) & (slip.norm(dim=-1) < 0.75)
        self.relative_speed = (velocities.mean(1) - velocity).norm(dim=-1)
        self.inside_patch = inside

    def _bounds(self, drones, nodes, ropes, rope_rot):
        lower, upper = super()._bounds(drones, nodes, ropes, rope_rot)
        if not hasattr(self, "ball"):
            return lower, upper
        world_ball, _ = self.ball.get_world_poses()
        self.ball_position = world_ball - self.envs_positions
        self.ball_velocity = self.ball.get_velocities()[..., :3]
        valid = self.released[:, None, None]
        position = self.ball_position[:, None]
        return (
            torch.cat((lower, torch.where(valid, position - self.ball_radius, lower[:, :1])), 1),
            torch.cat((upper, torch.where(valid, position + self.ball_radius, upper[:, :1])), 1),
        )

    def _sweep_gates(self):
        # The ball enters gate accounting at the station after release. Seed its
        # previous bound from its actual pose on that first released step.
        first = self.released & (self.progress_buf.long() == self.actual_release_step + 1)
        previous_min = self.previous_min.clone()
        previous_max = self.previous_max.clone()
        previous_min[:, -1] = torch.where(
            first[:, None], self.previous_ball - self.ball_radius, previous_min[:, -1]
        )
        previous_max[:, -1] = torch.where(
            first[:, None], self.previous_ball + self.ball_radius, previous_max[:, -1]
        )
        lower = self.current_min[:, None] - self.gate_offsets
        upper = self.current_max[:, None] - self.gate_offsets
        prior_lower = previous_min[:, None] - self.gate_offsets
        prior_upper = previous_max[:, None] - self.gate_offsets
        near = (torch.minimum(lower[:, 1, :, 0], prior_lower[:, 1, :, 0]) <= self.post_radius) & (
            torch.maximum(upper[:, 1, :, 0], prior_upper[:, 1, :, 0]) >= -self.post_radius
        )
        half = self.width_values[1] / 2
        margins = torch.minimum(
            torch.minimum(lower[:, 1, :, 1], prior_lower[:, 1, :, 1]) + half,
            half - torch.maximum(upper[:, 1, :, 1], prior_upper[:, 1, :, 1]),
        )
        self.wide_clearance = torch.minimum(
            self.wide_clearance,
            margins.masked_fill(~near | self.reset_pending[:, None], float("inf")).amin(1),
        )
        return gate_sweep(
            prior_lower, prior_upper, lower, upper, self.posts, self.post_radius, self.post_height
        )

    def _update_gate_progress(self):
        super()._update_gate_progress()
        self.previous_ball = self.ball_position.clone()

    def _shared_observation(self):
        return torch.cat(
            (
                super()._shared_observation(),
                self.released[:, None].float(),
                (self.ball_position - self.net_center) / 4,
            ),
            dim=-1,
        )

    def _compute_reward_and_done(self):
        self.forward_speed = self.group.net_nodes_view.get_velocities(clone=False)[..., 0].mean(1)
        t = self.progress_buf.long()
        self.load_hold = torch.where(self.supporting, self.load_hold + 1, 0)
        registered = self.load_hold >= math.ceil(self.station.support_seconds / self.dt)
        newly_loaded = registered & (self.loaded_at == 0)
        self.loaded_at = torch.where(newly_loaded, t, self.loaded_at)
        stable = registered & (self.attachment_error < 0.12) & (self.relative_speed < 0.45)
        self.settle_hold = torch.where(stable, self.settle_hold + 1, 0)
        settled = self.settle_hold >= math.ceil(self.station.settle_seconds / self.dt)
        self.settled_at = torch.where(settled & (self.settled_at == 0), t, self.settled_at)
        left_net = (self.separation < -0.05) | (~self.inside_patch & (self.separation < 0.10))
        missed = (
            self.released
            & (self.loaded_at == 0)
            & (left_net | (t - self.actual_release_step > math.ceil(1.5 / self.dt)))
        )
        dropped = (self.loaded_at > 0) & left_net
        window = self.released & (t - self.actual_release_step <= math.ceil(0.65 / self.dt))
        slow = window & (self.forward_speed < self.station.minimum_speed)
        self.last_support_step = torch.where(self.supporting, t, self.last_support_step)
        # A rolling ball may unload the surface for one or two solver steps.
        # Require recent support and current geometric containment at finish.
        retained = (self.loaded_at > 0) & self.inside_patch & ~left_net
        retained &= (self.last_support_step > 0) & (t - self.last_support_step <= 3)
        at_finish = self.fully_behind & (self.net_center[:, 0] >= self.cfg.task.finish_x)
        self.fully_behind &= (self.settled_at > 0) & retained & ~self.premature_release
        result = super()._compute_reward_and_done()
        stats = result["stats"]
        unsettled = (
            at_finish & ~self.fully_behind & ~(missed | dropped | slow | self.premature_release)
        )
        extra = missed | dropped | slow | self.premature_release | unsettled
        override = extra & ~result["terminated"][:, 0]
        stats["unstable"][:, 0] = torch.maximum(stats["unstable"][:, 0], override.float())
        stats["failure"][:, 0] = torch.maximum(stats["failure"][:, 0], override.float())
        result["truncated"] &= ~extra[:, None]
        stats["timeout"][:, 0] = result["truncated"][:, 0]
        result["terminated"] |= extra[:, None]
        result["done"] = result["terminated"] | result["truncated"]
        adjustment = 4.0 * newly_loaded - 12.0 * override
        result["agents", "reward"] = result["agents", "reward"] + adjustment[:, None, None]
        self.stats["return"] += adjustment[:, None]
        stats["return"] = self.stats["return"].clone()
        stats["failed_gate"][:, 0] = torch.where(
            override, (self.next_gate + 1).clamp(max=2), stats["failed_gate"][:, 0]
        )
        values = (
            self.released,
            self.loaded_at > 0,
            retained,
            self.settled_at > 0,
            missed,
            dropped,
            slow,
            self.load_speed,
            self.load_offset,
            (self.settled_at - self.loaded_at).clamp_min(0) * self.dt,
            self.wide_clearance.nan_to_num(posinf=0.0),
            self.peak_penetration,
            self.peak_support,
            self.release_x,
            self.release_net_z,
            self.actual_release_step,
            self.premature_release,
            unsettled,
        )
        for key, value in zip(self.loading_metrics, values):
            stats[key][:, 0] = value
        return result
