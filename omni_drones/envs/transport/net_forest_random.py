"""Four-drone loaded transport on certified randomized cylinder maps."""

import json
from pathlib import Path

from .differential_airframe import calibrate_airframe, disable_rotor_joint_drives
from .net_forest import NetForestLoaded
from .random_forest_course import RandomForestTrajectory, generate_map, restore_path, screen_map


class NetForestRandomLoaded(NetForestLoaded):
    def __init__(self, cfg, headless, layouts=None, routes=None):
        task = cfg.task
        if layouts is None and task.forest.map_file:
            data = json.loads(Path(task.forest.map_file).read_text())
            layouts = data['maps']
        if layouts is None:
            layouts = []
            for seed in range(task.forest.map_seed, task.forest.map_seed+task.random_forest.maximum_candidate_count):
                candidate = generate_map(task, seed)
                path, _ = screen_map(task, candidate)
                if path is not None:
                    layouts.append(candidate)
                    if len(layouts) == cfg.env.num_envs:
                        break
        if routes is None:
            routes = [RandomForestTrajectory(restore_path(task, layout), task) for layout in layouts]
        self.drone_envelope_radius_m = task.random_forest.get('airframe_envelope_radius_m', self.drone_envelope_radius_m)
        super().__init__(cfg, headless, layouts=layouts, routes=routes)
        if task.random_forest.get('use_physics_airframe_mass', False):
            calibrate_airframe(self)
        if task.random_forest.get('lee_position_gain_scale') is not None:
            self.controller.pos_gain.mul_(self.controller.pos_gain.new_tensor(task.random_forest.lee_position_gain_scale))
            self.controller.vel_gain.mul_(self.controller.vel_gain.new_tensor(task.random_forest.lee_velocity_gain_scale))
        ramp = task.random_forest.get('altitude_ramp_s', 0.)
        if ramp:
            t = self.formation.new_tensor(range(self.reference_table.size(1))) * self.dt
            u = (t/ramp).clamp_max(1.)
            # The assembly starts in its authored rigid pose, above its loaded hover height.
            nodes, _, _, _ = self._link_poses()
            z = nodes[..., 2].mean(1) - task.trajectory.height_m
            self.reference_table[:, :, 0, 2] += z[:, None]*(1-u**3*(10-15*u+6*u**2))
            self.reference_table[:, :, 1, 2] -= z[:, None]*30*u**2*(1-u)**2/ramp
            self.reference_table[:, :, 2, 2] -= z[:, None]*60*u*(1-u)*(1-2*u)/ramp**2
        # Author the articulation in the entrance buffer so its initial PhysX
        # solve cannot overlap a column at the template origin. NetGate expects
        # origin-relative reset templates before applying each requested start.
        self.hover_position[..., 0] -= task.start_x
        for positions, *_ in self.reset_templates:
            positions[..., 0] -= task.start_x

    def _spawn_assembly(self):
        super()._spawn_assembly(spawn_x=float(self.cfg.task.start_x))

    def _post_clone(self):
        super()._post_clone(spawn_x=float(self.cfg.task.start_x))
        if self.cfg.task.random_forest.get('disable_rotor_joint_drive', False):
            disable_rotor_joint_drives(self)
