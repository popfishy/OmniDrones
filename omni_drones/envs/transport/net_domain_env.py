"""Mixed rigid payloads on the original open tree net (import after Kit starts)."""

import numpy as np
import omni.usd
from pxr import Gf, UsdGeom, UsdPhysics
import torch
from scipy.spatial.transform import Rotation

from omni_drones.envs.transport.net_capture_cube import NetCaptureCube


def inertia(case):
    squared = np.square(case['dimensions'])
    if case['shape'] == 'sphere':
        return case['mass'] * squared / 10
    return case['mass'] * (squared.sum() - squared) / 12


class _DomainNet(NetCaptureCube):
    def __init__(self, cfg, assignments, camera=False):
        self.cases = assignments
        self.camera = camera
        if camera:
            self.camera_xy = np.array(assignments[0]['offset']) + [camera, 0.]
        super().__init__(cfg, headless=True)
        tensor = self.formation.new_tensor
        self.start_z = tensor([case['dz'] for case in assignments])
        self.heights = tensor([case['heights'] for case in assignments])
        self.half_cube = tensor([case['dimensions'] for case in assignments])[:, None] / 2
        self.spheres = tensor([case['shape'] == 'sphere' for case in assignments]).bool()[:, None]
        mass = tensor([case['mass'] for case in assignments])
        torch.testing.assert_close(self.cube.get_masses().flatten(), mass, atol=1e-6, rtol=0.)
        diagonal = tensor(np.stack([inertia(case) for case in assignments]))
        torch.testing.assert_close(self.cube.get_inertias().reshape(-1, 3, 3), diagonal.diag_embed(), atol=1e-7, rtol=0.)
        self.gravity_comp = -mass[:, None] * tensor(cfg.sim.gravity)
        self.initial_rotation = tensor(self.quaternions)
        self.depth_stop = torch.zeros_like(self.released)
        self.stop_time = torch.zeros_like(self.first_contact)
        self.touch_span = torch.zeros_like(self.first_contact)
        self.loss_time = torch.zeros_like(self.first_contact)
        self.max_virtual = torch.zeros_like(self.first_contact)
        self._fit_net()

    def _post_clone(self):
        super()._post_clone()
        stage = omni.usd.get_context().get_stage()
        self.quaternions = np.roll(Rotation.from_euler('xyz', [case['rpy'] for case in self.cases], degrees=True).as_quat(), 1, axis=1)
        for path, case, quaternion in zip(self.envs_prim_paths, self.cases, self.quaternions):
            prim = stage.GetPrimAtPath(f'{path}/CaptureCube')
            prim.SetTypeName('Sphere' if case['shape'] == 'sphere' else 'Cube')
            if case['shape'] == 'sphere':
                UsdGeom.Sphere(prim).CreateRadiusAttr(case['dimensions'][0] / 2)
            else:
                UsdGeom.Cube(prim).CreateSizeAttr(1.)
            prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*case['target']))
            xform = UsdGeom.Xformable(prim)
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(Gf.Vec3d(*case['target']))
            xform.AddOrientOp().Set(Gf.Quatf(*quaternion))
            xform.AddScaleOp().Set(Gf.Vec3f(1.) if case['shape'] == 'sphere' else Gf.Vec3f(*case['dimensions']))
            properties = UsdPhysics.MassAPI(prim)
            properties.CreateMassAttr(case['mass'])
            properties.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia(case)))
            if self.camera:
                group = stage.GetPrimAtPath(f'{path}/{self.group.name}_0')
                origin = group.GetAttribute('xformOp:translate')
                origin.Set(type(origin.Get())(*self.camera_xy, origin.Get()[2]))

    def _fit_net(self):
        carrier, net = self.reset_templates
        left = self.heights[:, 2] - self.heights[:, 0]
        tilt = -torch.asin(left / 1.25)
        net[1][:, 0, 0] = torch.cos(tilt / 2)
        net[1][:, 0, 1] = torch.sin(tilt / 2)
        net[0][:, 0, 2] += self.heights[:, 0]
        names = self.group.net_articulation_view.dof_names
        for row in range(6):
            rise = torch.lerp(self.heights[:, 1] - self.heights[:, 0], self.heights[:, 3] - self.heights[:, 2], row / 5)
            net[2][:, 0, names.index(f'net_h_{row}_0:1')] = -torch.asin(rise / (1.125 * torch.cos(tilt)))
        view = self.group.net_articulation_view
        view.set_world_poses(net[0], net[1])
        view.set_joint_positions(net[2])
        self.sim.physics_sim_view.update_articulations_kinematic()
        nodes = self.group.net_nodes_view.get_world_poses(clone=True)[0]
        shift = nodes.mean(1) - self.envs_positions
        if self.camera:
            shift[:, :2] -= shift.new_tensor(self.camera_xy)
        shift[:, 2] = 0.
        net[0].sub_(shift[:, None])
        corners = nodes[:, self.group.corner_indices] - shift[:, None]
        carrier[0][..., :2] = corners[..., :2]
        carrier[0][..., 2] += self.heights

    def _reset_offset(self, env_ids, starts):
        if self.camera:
            starts = starts - starts.new_tensor(self.camera_xy)
        return torch.column_stack((starts, self.start_z[env_ids]))

    def _reset_idx(self, ids):
        for field in (self.depth_stop, self.stop_time, self.touch_span, self.loss_time, self.max_virtual):
            field[ids] = 0
        super()._reset_idx(ids)
        self.command_position[ids, :, 2] += self.heights[ids]

    def _contact_valid(self, force, velocity, depth):
        now = self.progress_buf * self.control_dt + (self.physics_tick + 1) * self.dt
        self.stop_time.copy_(torch.where((depth > .045) & ~self.depth_stop, now, self.stop_time))
        self.depth_stop |= depth > .045
        self.peak_depth.copy_(torch.where(self.stop_time == now, depth, self.peak_depth))
        valid = super()._contact_valid(force, velocity, depth) & ~self.depth_stop
        first = valid & ~self.released & (force.norm(dim=-1) >= self.assessment.contact_threshold_n)
        altitude = self.drone.pos[..., 2]
        self.touch_span.copy_(torch.where(first, altitude.amax(1) - altitude.amin(1), self.touch_span))
        return valid

    def _apply_payload_forces(self):
        active = self.segment.active.clone()
        super()._apply_payload_forces()
        now = self.progress_buf * self.control_dt + (self.physics_tick + 1) * self.dt
        self.loss_time.copy_(torch.where(active & ~self.segment.active & (self.loss_time == 0.), now, self.loss_time))

    def _update_payload_state(self):
        super()._update_payload_state()
        self.max_virtual.copy_(torch.maximum(self.max_virtual, self.virtual_error))
