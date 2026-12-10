"""Shared Lee controller calibration for the tethered DifferentialUAV asset."""

import math

import omni.usd
from pxr import UsdPhysics

from omni_drones.controllers.lee_position_controller import compute_parameters


def calibrate_airframe(env):
    stage = omni.usd.get_context().get_stage()
    aircraft = stage.GetPrimAtPath(env.drone.base_link.prim_paths[0]).GetParent()
    links = [aircraft.GetChild('base_link'),
             *(aircraft.GetChild(f'rotor_{i}') for i in range(env.drone.num_rotors))]
    mass_apis = [UsdPhysics.MassAPI(link) for link in links]
    masses = [api.GetMassAttr().Get() for api in mass_apis]
    offsets = [link.GetAttribute('xformOp:translate').Get() for link in links]
    centers = [[a+b for a, b in zip(api.GetCenterOfMassAttr().Get(), offset)]
               for api, offset in zip(mass_apis, offsets)]
    mass = sum(masses)
    cx, cy = [sum(m*c[axis] for m, c in zip(masses, centers))/mass for axis in (0, 1)]
    x, y = zip(*[(offset[0]-cx, offset[1]-cy) for offset in offsets[1:]])
    geometry = {**env.drone.params['rotor_configuration'],
                'arm_lengths': [math.hypot(a, b) for a, b in zip(x, y)],
                'rotor_angles': [math.atan2(b, a) for a, b in zip(x, y)]}
    inertia = env.drone.params['inertia']
    diagonal = env.controller.mass.new_tensor([inertia[a] for a in ('xx', 'yy', 'zz')]+[1.]).cpu().diag()
    env.controller.mixer.copy_(compute_parameters(geometry, diagonal))
    env.load_acceleration.mul_(env.controller.mass / mass)
    env.controller.mass.fill_(mass)


def disable_rotor_joint_drives(env):
    stage = omni.usd.get_context().get_stage()
    for index, root in enumerate(env.envs_prim_paths):
        group = env.group.name + ('_0' if index == 0 else '_1')
        for drone in range(env.group.num_drones):
            base = stage.GetPrimAtPath(f'{root}/{group}/tether_{drone}/{env.drone.name.lower()}/base_link')
            for child in base.GetChildren():
                if child.GetName().startswith('rotor') and child.IsA(UsdPhysics.RevoluteJoint):
                    drive = UsdPhysics.DriveAPI.Get(child, 'angular')
                    if drive:
                        drive.CreateDampingAttr(0.)
                        drive.CreateStiffnessAttr(0.)
                        drive.CreateTargetVelocityAttr(0.)
