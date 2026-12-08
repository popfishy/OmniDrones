"""Known-map transport of a mounted sphere through seeded cylindrical obstacles."""

import json
import math
from pathlib import Path

import numpy as np
import omni.usd
import torch
from pxr import Gf, UsdGeom, UsdPhysics

from omni_drones.utils.torch import quat_axis

from .forest_course import ForestTrajectory, generate_map, geometric_corridor, plan_route
from .gate_geometry import cylinder_clearance
from .net_gate import NetGate
from .net_gate_course import NetGateCourse


def prepare_map(task, layout):
    openings, reason = geometric_corridor(task, layout)
    if reason:
        return None, {'status': 'infeasible_map', 'reason': reason}
    path, reason = plan_route(task, layout, openings)
    if reason:
        return None, {'status': 'planning_failure', 'reason': reason}
    route = ForestTrajectory(path, task)
    return route, {'status': 'planned', **route.diagnostics()}


class NetForestLoaded(NetGate):
    _observation_size = 51
    _extra_stats = (
        'complete_success', 'entered', 'exited', 'entry_step', 'exit_step',
        'transit_seconds', 'mean_forward_m_s', 'peak_speed_m_s', 'minimum_clearance_m',
        'minimum_spacing_m', 'peak_flight_attachment_m', 'first_failure_step',
        'first_failure_code', 'first_component', 'first_cylinder', 'entry_width_m',
        'minimum_width_m', 'exit_width_m', 'position_rmse_m', 'payload_retained',
    )
    _mount_cargo = NetGateCourse._mount_cargo

    def __init__(self, cfg, headless, layouts=None, routes=None):
        task = cfg.task
        self.cargo_node = 14
        self.cargo_mass = float(task.payload_mass)
        self.cargo_radius = float(task.payload_radius)
        self.cargo_offset = self.cargo_radius + 0.02
        if cfg.sim.substeps != 1 or self.cargo_mass <= 0:
            raise ValueError('Forest transport requires a mounted payload and one simulation substep')
        if layouts is None:
            if task.forest.map_file:
                layouts = json.loads(Path(task.forest.map_file).read_text())
                if isinstance(layouts, dict):
                    layouts = [layouts]
            else:
                layouts = [generate_map(task, task.forest.map_seed + i) for i in range(cfg.env.num_envs)]
        if len(layouts) != cfg.env.num_envs:
            raise ValueError('Supply one map per environment')
        self.layouts = layouts
        self.routes = routes if routes is not None else [prepare_map(task, layout)[0] for layout in layouts]
        if any(route is None for route in self.routes):
            raise ValueError('No feasible smooth reference on at least one map')
        super().__init__(cfg, headless)
        self.load_acceleration[..., 2] += abs(cfg.sim.gravity[2]) * self.cargo_mass / (4 * self.controller.mass)
        self.group.virtual_edge_stiffness = float(task.payload_edge_stiffness)
        self.group.virtual_edge_damping = float(task.payload_edge_damping)
        self.group.virtual_edge_max_force = float(task.payload_edge_max_force)
        self.field_half = self.formation.new_tensor(task.field_size) / 2
        self.env_index = torch.arange(self.num_envs, device=self.device)
        self.final_steps = self.env_index.new_tensor([math.ceil(r.times[-1] / self.dt) for r in self.routes])
        self.max_episode_length = min(self.max_episode_length, int(self.final_steps.max()) + math.ceil(2 / self.dt))
        if int(self.final_steps.max()) >= self.max_episode_length:
            raise ValueError('Increase the episode limit for the slowest reference')
        times = np.arange(self.max_episode_length + 2) * self.dt
        self.reference_table = self.formation.new_tensor(np.stack([r.sample(times) for r in self.routes]))
        self.width_table = self.formation.new_tensor(np.stack([r.width(times) for r in self.routes]))
        self.offset_table = self.formation.new_tensor(np.stack([
            route.offsets(times, points) for route, points in zip(self.routes, self.formation.cpu().numpy())
        ]))
        self.nominal_offset = self.hover_position[..., 2].mean(1) - task.trajectory.height_m
        ref = task.trajectory
        self.position_gain = self.formation.new_tensor(ref.center_position_gain)
        self.velocity_gain = self.formation.new_tensor(ref.center_velocity_gain)
        self.correction_cap = self.formation.new_tensor(ref.center_max_correction_m)
        self.residual_scale = self.formation.new_tensor(ref.residual_position_m)
        self.residual_alpha = -math.expm1(-self.dt / ref.residual_filter_s)
        self.measurement_alpha = -math.expm1(-self.dt / ref.measurement_filter_s)
        self.residual = torch.zeros_like(self.formation)
        self.feedforward = torch.zeros_like(self.formation)
        self.filtered_velocity = torch.zeros_like(self.hover_position[:, 0])
        count = max(len(layout['cylinders']) for layout in layouts)
        padded = np.zeros((self.num_envs, count, 4))
        padded[..., 0] = 1e5
        for i, layout in enumerate(layouts):
            padded[i, :len(layout['cylinders'])] = layout['cylinders']
        self.obstacles = self.formation.new_tensor(padded)
        self.component_count = self.previous_min.size(1)
        self.entry_step = torch.zeros_like(self.env_index)
        self.exit_step = self.entry_step.clone()
        self.first_step = self.entry_step.clone()
        self.first_code = self.entry_step.clone()
        self.first_component = self.entry_step.new_full(self.entry_step.shape, -1)
        self.first_cylinder = self.first_component.clone()
        self.min_clearance = self.formation.new_full((self.num_envs,), float('inf'))
        self.min_spacing = self.min_clearance.clone()
        self.min_width = self.min_clearance.clone()
        self.peak_speed = self.formation.new_zeros(self.num_envs)
        self.peak_attachment = self.peak_speed.clone()
        self.entry_width = self.peak_speed.clone()
        self.exit_width = self.peak_speed.clone()
        self.position_error_sum = self.peak_speed.clone()
        self.position_error_samples = self.entry_step.clone()

    def _design_scene(self):
        self._spawn_assembly()
        stage = omni.usd.get_context().get_stage()
        root = self.template_env_ns
        floor = UsdGeom.Cube.Define(stage, f'{root}/Floor')
        floor.CreateSizeAttr(1.)
        floor.AddTranslateOp().Set((0., 0., -.06))
        floor.AddScaleOp().Set((*self.cfg.task.field_size, .12))
        floor.CreateDisplayColorAttr([(0.24, 0.30, 0.23)])
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        for name, x, color in (('Entry', self.cfg.task.entry_x, (.24, .70, .88)),
                               ('Exit', self.cfg.task.exit_x, (.90, .73, .20))):
            line = UsdGeom.Cube.Define(stage, f'{root}/{name}')
            line.CreateSizeAttr(1.)
            line.AddTranslateOp().Set((float(x), 0., .012))
            line.AddScaleOp().Set((.07, self.cfg.task.field_size[1], .024))
            line.CreateDisplayColorAttr([color])
        self._spawn_obstacles(stage, root, self.layouts[0])
        self._mount_cargo(stage, f'{root}/{self.group.name}_0')

    @staticmethod
    def _spawn_obstacles(stage, root, layout):
        for index, (x, y, radius, height) in enumerate(layout['cylinders']):
            cylinder = UsdGeom.Cylinder.Define(stage, f'{root}/Forest/Trunk_{index}')
            cylinder.CreateRadiusAttr(radius)
            cylinder.CreateHeightAttr(height)
            cylinder.CreateDisplayColorAttr([(0.44, .28 + .04*(index % 4), .15)])
            UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
            op = cylinder.GetOrderedXformOps()
            (op[0] if op else cylinder.AddTranslateOp()).Set(Gf.Vec3d(x, y, height / 2))

    def _post_clone(self, spawn_x=0.0):
        super()._post_clone(spawn_x=spawn_x)
        stage = omni.usd.get_context().get_stage()
        for root, layout in zip(self.envs_prim_paths[1:], self.layouts[1:]):
            for index in range(len(layout['cylinders']), len(self.layouts[0]['cylinders'])):
                stage.OverridePrim(f'{root}/Forest/Trunk_{index}').SetActive(False)
            self._spawn_obstacles(stage, root, layout)
            self._mount_cargo(stage, f'{root}/{self.group.name}_1')

    def _link_poses(self):
        nodes, rotation, ropes, rope_rotation = super()._link_poses()
        cargo_axis = quat_axis(rotation[:, self.cargo_node], axis=2)
        self.cargo_pos = nodes[:, self.cargo_node] + self.cargo_offset * cargo_axis
        return nodes, rotation, ropes, rope_rotation

    def _bounds(self, drones, nodes, ropes, rope_rot):
        lower, upper = super()._bounds(drones, nodes, ropes, rope_rot)
        ball = self.cargo_pos[:, None]
        return torch.cat((lower, ball - self.cargo_radius), 1), torch.cat((upper, ball + self.cargo_radius), 1)

    def _reset_idx(self, env_ids):
        for value in (self.entry_step, self.exit_step, self.first_step, self.first_code, self.residual,
                      self.feedforward, self.peak_attachment, self.peak_speed, self.entry_width,
                      self.exit_width, self.position_error_sum, self.position_error_samples, self.filtered_velocity):
            value[env_ids] = 0
        for value in (self.min_clearance, self.min_spacing, self.min_width):
            value[env_ids] = float('inf')
        self.first_component[env_ids] = self.first_cylinder[env_ids] = -1
        super()._reset_idx(env_ids)

    def _target_acceleration(self):
        return self.load_acceleration + self.feedforward

    def _pre_sim_step(self, tensordict):
        step = (self.progress_buf.long() + 1).clamp_max(self.reference_table.shape[1] - 1)
        p, v, a = self.reference_table[self.env_index, step].unbind(1)
        dp, dv, da = self.offset_table[self.env_index, step].unbind(1)
        self.last_action = tensordict['agents', 'action'].nan_to_num().clamp(-1, 1)
        target = self.last_action * self.residual_scale
        mean = target.mean(1, keepdim=True)
        change = self.residual_alpha * (mean + .30*(target-mean) - self.residual)
        self.residual += change
        correction = self.position_gain*(p-self.net_center) + self.velocity_gain*(v-self.filtered_velocity)
        center = p + correction.clamp(-self.correction_cap, self.correction_cap)
        center[:, 2] += self.nominal_offset
        self.command_position[:] = center[:, None] + dp + self.residual
        self.command_velocity[:] = v[:, None] + dv + change / self.dt
        self.feedforward[:] = a[:, None] + da
        self._apply_control()

    def _update_gate_progress(self):
        step = self.progress_buf.long().clamp_max(self.reference_table.shape[1] - 1)
        self.reference_position, self.reference_velocity, self.reference_acceleration = self.reference_table[self.env_index, step].unbind(1)
        velocities = self.group.net_nodes_view.get_velocities(clone=False)
        _, rotation = self.group.net_nodes_view.get_world_poses(clone=False)
        offset = quat_axis(rotation[:, self.cargo_node], axis=2) * (
            self.cargo_mass * self.cargo_offset / (self.cargo_mass + self.group.node_mass))
        self.net_velocity = velocities[..., :3].mean(1) - torch.linalg.cross(velocities[:, self.cargo_node, 3:], offset) / self.group.n_nodes
        filtered = self.filtered_velocity.lerp(self.net_velocity, self.measurement_alpha)
        self.filtered_velocity = torch.where(self.reset_pending[:, None], self.net_velocity, filtered)
        active = ~self.reset_pending
        previous_min = torch.where(self.reset_pending[:, None, None], self.current_min, self.previous_min)
        previous_max = torch.where(self.reset_pending[:, None, None], self.current_max, self.previous_max)
        clearance = cylinder_clearance(previous_min, previous_max, self.current_min, self.current_max, self.obstacles)
        self.step_clearance, obstacle = clearance.flatten(1).min(1)
        self.step_component = obstacle // self.obstacles.size(1)
        self.step_cylinder = obstacle % self.obstacles.size(1)
        new_hit = active & (self.step_clearance <= 0) & ~self.contact
        self.first_component = torch.where(new_hit, self.step_component, self.first_component)
        self.first_cylinder = torch.where(new_hit, self.step_cylinder, self.first_cylinder)
        self.contact |= new_hit
        occupied_x = self.current_max[..., 0].amax(1)
        rear_x = self.current_min[..., 0].amin(1)
        self.overlaps_forest = active & (occupied_x >= self.cfg.task.entry_x) & (rear_x <= self.cfg.task.exit_x)
        self.width = self.current_max[..., 1].amax(1) - self.current_min[..., 1].amin(1)
        enters = active & (self.entry_step == 0) & (self.net_center[:, 0] >= self.cfg.task.entry_x)
        exits = active & (self.entry_step > 0) & (self.exit_step == 0) & (rear_x > self.cfg.task.exit_x)
        self.entry_step = torch.where(enters, step, self.entry_step)
        self.exit_step = torch.where(exits, step, self.exit_step)
        self.entry_width = torch.where(enters, self.width, self.entry_width)
        self.exit_width = torch.where(exits, self.width, self.exit_width)
        measurement = self.overlaps_forest & (self.exit_step == 0)
        self.min_width = torch.minimum(self.min_width, self.width.masked_fill(~measurement, torch.inf))
        self.min_clearance = torch.minimum(self.min_clearance, self.step_clearance.masked_fill(~active, torch.inf))
        drones = (self.current_min[:, :4] + self.current_max[:, :4]) / 2
        self.spacing = (drones[:, (0, 0, 0, 1, 1, 2)] - drones[:, (1, 2, 3, 2, 3, 3)]).norm(dim=-1).amin(1)
        self.min_spacing = torch.minimum(self.min_spacing, self.spacing.masked_fill(~active, torch.inf))

    def _shared_observation(self):
        step = self.progress_buf.long().clamp_max(self.width_table.shape[1] - 1)
        boundaries = torch.stack((self.cfg.task.exit_x - self.net_center[:, 0], -self.net_center[:, 1]), 1)
        return torch.cat((super()._shared_observation(), boundaries / 5,
                          (self.entry_step > 0)[:, None].float(), self.reference_position-self.net_center,
                          self.reference_velocity-self.net_velocity, self.reference_acceleration,
                          (step/self.final_steps)[:, None], self.width_table[self.env_index, step, None]), dim=1)

    def _out_of_bounds(self):
        return ((self.current_min[..., 2].amin(1) <= .2)
                | (self.current_max[..., 2].amax(1) >= self.cfg.task.ceiling_m)
                | (self.current_min[..., :2].amin(1) < -self.field_half).any(1)
                | (self.current_max[..., :2].amax(1) > self.field_half).any(1))

    def _mission_complete(self):
        return ((self.exit_step > 0) & (self.progress_buf >= self.final_steps)
                & (self.net_center[:, 0] >= self.cfg.task.assessment.minimum_terminal_x_m))

    def _lateral_error(self, net_y):
        return net_y - self.reference_position[:, 1]

    def _compute_reward_and_done(self):
        criteria = self.cfg.task.assessment
        step = self.progress_buf.long()
        moving = (self.entry_step > 0) & (self.exit_step == 0)
        self.peak_speed = torch.maximum(self.peak_speed, self.filtered_velocity.norm(dim=-1) * self.overlaps_forest)
        startup = step*self.dt <= 2.8
        self.peak_attachment = torch.maximum(self.peak_attachment, self.attachment_error * ~startup)
        error = (self.reference_position - self.net_center).norm(dim=-1)
        self.position_error_sum += error.square().nan_to_num() * moving
        self.position_error_samples += moving
        elapsed = (self.exit_step - self.entry_step).clamp_min(0) * self.dt
        # Entry is the geometric centre crossing; exit requires the full assembly.
        mean_speed = torch.where(elapsed > 0, (self.cfg.task.exit_x-self.cfg.task.entry_x)/elapsed.clamp_min(self.dt), 0.)
        goal = criteria.minimum_fast_mean_m_s if self.cfg.task.forest.speed == 'fast' else criteria.minimum_conservative_mean_m_s
        failures = torch.stack((self.contact, self._out_of_bounds(),
            self.step_clearance < criteria.minimum_clearance_m, self.spacing < criteria.minimum_spacing_m,
            self.attachment_error > torch.where(startup, criteria.maximum_startup_attachment_m, criteria.maximum_attachment_m),
            moving & (self.filtered_velocity[:, 0] < criteria.minimum_forward_m_s),
            (self.exit_step == step) & (self.exit_step > 0) & (mean_speed < goal)), dim=1)
        first = (self.first_step == 0) & failures.any(1)
        self.first_step = torch.where(first, step, self.first_step)
        self.first_code = torch.where(first, failures.long().argmax(1)+1, self.first_code)
        result = super()._compute_reward_and_done()
        stats = result['stats']
        route = stats['stage_success'][:, 0].bool()
        values = (route & (self.first_step == 0), self.entry_step > 0, self.exit_step > 0, self.entry_step, self.exit_step,
                  elapsed, mean_speed, self.peak_speed, self.min_clearance, self.min_spacing, self.peak_attachment,
                  self.first_step, self.first_code, self.first_component, self.first_cylinder,
                  self.entry_width, self.min_width, self.exit_width,
                  (self.position_error_sum/self.position_error_samples.clamp_min(1)).sqrt(), route)
        for key, value in zip(self._extra_stats, values):
            self.stats[key][:, 0] = value.nan_to_num(posinf=0) if value.is_floating_point() else value
            stats[key][:, 0] = self.stats[key][:, 0]
        return result
