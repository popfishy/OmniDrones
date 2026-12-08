"""Render the rotor phases and exposure blur from the simulated motor speeds."""

import math

import numpy as np
import omni.usd
from pxr import Gf, UsdGeom
import torch


class RotorVisuals:
    def __init__(self, drone):
        stage = omni.usd.get_context().get_stage()
        self.drone = drone
        self.phase = torch.zeros_like(drone.throttle[0], dtype=torch.float64)
        self.previous_speed = self.angular_velocity()
        self.rotations = []
        self.blurs = []
        for path in drone.base_link.prim_paths[:self.phase.shape[0]]:
            body = stage.GetPrimAtPath(path)
            for i in range(drone.num_rotors):
                rotor = body.GetParent().GetChild(f'rotor_{i}')
                original = rotor.GetChild('visuals')
                if not original.IsA(UsdGeom.Mesh):
                    raise ValueError(f'Missing visual blade mesh on {rotor.GetPath()}')
                UsdGeom.Imageable(rotor).MakeInvisible()
                hub = UsdGeom.Xform.Define(stage, path+f'/PropellerRender_{i}')
                offset = rotor.GetAttribute('xformOp:translate').Get()
                hub.AddTranslateOp().Set(Gf.Vec3d(*offset))
                phase = hub.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble)
                phase.Set(0.)
                blade = stage.DefinePrim(hub.GetPath().AppendChild('Blade'))
                blade.GetReferences().AddInternalReference(original.GetPath())
                self.rotations.append(phase)
                points = np.asarray(UsdGeom.Mesh(original).GetPointsAttr().Get())
                transform = np.array(UsdGeom.Xformable(original).GetLocalTransformation())
                points = points@transform[:3, :3]+transform[3, :3]
                radius = float(np.linalg.norm(points[:, :2], axis=1).max())
                color = (0.64, 0.15, 0.13) if drone.params['name'] == 'hummingbird' else (0.24, 0.27, 0.30)
                self.blurs.append(self.blur_mesh(stage, hub.GetPath(), radius, color))

    @staticmethod
    def blur_mesh(stage, hub, radius, color):
        mesh = UsdGeom.Mesh.Define(stage, hub.AppendChild('Exposure'))
        angles = np.linspace(0., math.tau, 48, endpoint=False)
        band = [Gf.Vec3f(float(radius*f*np.cos(a)), float(radius*f*np.sin(a)), 0.007)
                for f in (0.29, 0.56, 0.95, 1.) for a in angles]
        faces = [[i+j*48, (i+1)%48+j*48, (i+1)%48+(j+1)*48, i+(j+1)*48]
                 for j in range(3) for i in range(48)]
        mesh.CreatePointsAttr(band)
        mesh.CreateFaceVertexCountsAttr([4]*len(faces))
        mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorPrimvar().Set([Gf.Vec3f(*color)])
        return mesh.CreateDisplayOpacityPrimvar('vertex')

    def angular_velocity(self):
        return (self.drone.throttle[0]*self.drone.MAX_ROT_VEL*self.drone.directions[0]).to(self.phase.dtype)

    def advance(self, dt):
        speed = self.angular_velocity()
        self.phase.add_((self.previous_speed+speed)*(0.5*dt)).remainder_(math.tau)
        self.previous_speed = speed

    def render(self):
        angles = self.phase.rad2deg().flatten().tolist()
        speeds = self.previous_speed.abs().flatten().tolist()
        for rotation, blur, angle, speed in zip(self.rotations, self.blurs, angles, speeds):
            rotation.Set(angle)
            exposure = min(1., speed/(120.*math.pi))
            blur.Set([opacity*exposure for opacity in (0., 0.16, 0.24, 0.) for _ in range(48)])
