"""Isaac Sim 4.1 CPU PhysX batch with unilateral massless cable constraints."""

import numpy as np
from scipy.spatial.transform import Rotation

from research.marts.planner import GRAVITY, INERTIA, LENGTH, MASS, norm
from omni_drones.controllers.indi import IncrementalController, feedforward, hopf


DT = .001
SUBSTEPS = 3
CONTROL = DT * SUBSTEPS
ARM = .14 * np.sqrt(2) / 4
YAW = .0029678630551771 / .4170353998068477
MIX = np.array([[1., 1., 1., 1.], [-ARM, ARM, ARM, -ARM],
                [-ARM, ARM, -ARM, ARM], [-YAW, -YAW, YAW, YAW]])
UNMIX = np.linalg.inv(MIX)
ROTOR_MAX = MASS * 30 / 4
MOTOR_TAU = .015


def cable_forces(delta, relative_velocity, thrust, masses):
    free = delta + DT * relative_velocity + DT**2 * thrust / MASS
    directions = delta / np.maximum(norm(delta)[..., None], 1e-10)
    inverse_mass = np.eye(3) / MASS + (directions @ directions.swapaxes(1, 2)) / masses[:, None, None]
    demand = ((free * directions).sum(axis=-1) - LENGTH) / DT**2
    transverse = DT * (relative_velocity - (relative_velocity * directions).sum(axis=-1, keepdims=True) * directions)
    demand += (transverse**2).sum(axis=-1) / (2 * LENGTH * DT**2)
    tension = np.linalg.solve(inverse_mass, demand[..., None])[..., 0]
    if np.any(tension < 0.):
        for _ in range(12):
            for corner in range(3):
                residual = demand[:, corner] - np.sum(inverse_mass[:, corner] * tension, axis=1)
                tension[:, corner] = np.maximum(0., tension[:, corner] + residual / inverse_mass[:, corner, corner])
    return tension[..., None] * directions


def body(stage, path, mass, inertia, radius, position):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
    sphere = UsdGeom.Sphere.Define(stage, path)
    sphere.CreateRadiusAttr(radius)
    sphere.AddTranslateOp().Set(Gf.Vec3d(*position))
    prim = sphere.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr(mass)
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia.tolist()))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0.))
    mass_api.CreatePrincipalAxesAttr(Gf.Quatf(1.))
    physics = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    physics.CreateLinearDampingAttr(0.)
    physics.CreateAngularDampingAttr(0.)
    physics.CreateSleepThresholdAttr(0.)
    physics.CreateSolverPositionIterationCountAttr(16)
    physics.CreateSolverVelocityIterationCountAttr(4)


class Scene:
    def __init__(self, masses):
        from omni.isaac.core import SimulationContext
        from omni.isaac.core.utils.stage import get_current_stage
        import omni.physics.tensors as tensors

        self.sim = SimulationContext(physics_dt=DT, rendering_dt=.04, stage_units_in_meters=1.,
                                     backend='numpy', device='cpu', sim_params={'use_gpu': False,
                                     'gravity': (-GRAVITY).tolist(), 'use_gpu_pipeline': False})
        stage = get_current_stage()
        self.offset = np.zeros((len(masses), 3))
        self.offset[:, 1] = (np.arange(len(masses)) % 4 - 1.5) * 5
        self.offset[:, 0] = (np.arange(len(masses)) // 4 - 1) * 5
        self.masses = masses
        paths = []
        for slot, mass in enumerate(masses):
            root = f'/World/set_{slot:03d}'
            load = root + '/body_3'
            center = self.offset[slot] + [0., 0., 2.]
            body(stage, load, float(mass), np.full(3, mass * .4 * .04**2), .04, center)
            for corner in range(3):
                name = root + f'/body_{corner}'
                paths.append(name)
                angle = corner * 2 * np.pi / 3
                body(stage, name, MASS, INERTIA, .07, center + [.77*np.cos(angle), .77*np.sin(angle), .92])
            paths.append(load)
        self.sim.reset()
        self.physics = tensors.create_simulation_view('numpy')
        self.view = self.physics.create_rigid_body_view('/World/set_*/body_*')
        self.index = np.array([self.view.prim_paths.index(path) for path in paths])
        self.all_ids = np.arange(len(paths), dtype=np.uint32)
        self.transforms = np.zeros((len(paths), 7), dtype=np.float32)
        self.transforms[:, 6] = 1.
        self.forces = np.zeros((len(paths), 3), dtype=np.float32)
        self.torques = self.forces.copy()
        self.vehicles = self.index.reshape(-1, 4)[:, :3].ravel()
        self.payloads = self.index[3::4]
        if not np.allclose(self.view.get_masses()[self.payloads].ravel(), masses):
            raise RuntimeError('PhysX mass or slot mapping mismatch')

    def reset(self, positions, load, attitude, perturbation):
        self.transforms[self.vehicles, :3] = (positions + self.offset[:, None]).reshape(-1, 3)
        self.transforms[self.payloads, :3] = load + self.offset
        self.transforms[self.vehicles, 3:] = attitude.as_quat()
        self.view.set_transforms(self.transforms, self.all_ids)
        velocities = np.zeros((len(self.index), 6), dtype=np.float32)
        velocities[self.index, :3] = np.repeat(perturbation, 4, axis=0)
        self.view.set_velocities(velocities, self.all_ids)

    def state(self):
        poses = self.view.get_transforms()[self.index].astype(float).reshape(-1, 4, 7)
        velocities = self.view.get_velocities()[self.index].astype(float).reshape(-1, 4, 6)
        positions = poses[..., :3] - self.offset[:, None]
        attitude = Rotation.from_quat(poses[:, :3, 3:].reshape(-1, 4))
        drone_vel = velocities[:, :3].reshape(-1, 6)
        return positions, attitude, drone_vel[:, :3], attitude.inv().apply(drone_vel[:, 3:]), velocities[:, 3, :3]

    def advance(self, wrench):
        positions, rotation, velocity, _, load_velocity = self.state()
        thrust = rotation.as_matrix()[:, :, 2] * wrench[:, :1]
        reaction = cable_forces(positions[:, :3] - positions[:, 3:],
                                velocity.reshape(-1, 3, 3) - load_velocity[:, None],
                                thrust.reshape(-1, 3, 3), self.masses)
        self.forces[self.vehicles] = thrust - reaction.reshape(-1, 3)
        self.forces[self.payloads] = reaction.sum(axis=1)
        self.torques[self.vehicles] = rotation.apply(wrench[:, 1:])
        self.view.apply_forces_and_torques_at_position(self.forces, self.torques, None, self.all_ids, True)
        self.sim.step(render=False)
        return thrust, reaction


def control_references(reference, slots):
    omega, derivative = feedforward(reference['acc'] + GRAVITY + reference['force'] / MASS, CONTROL)
    return [np.tile(values, (1, slots, 1)) for values in
            (reference['pos'], reference['vel'], reference['acc'], reference['force'], omega, derivative)]


def run(scene, plan, masses, modes, repeats, hover=False, monitor=None, duration=None):
    slots = len(modes)
    times = np.arange(0., duration or (4.5 if hover else plan.duration + 2.4), CONTROL)
    reference = plan.sample(np.zeros_like(times) if hover else times - 1.2)
    thrust = np.tile(reference['force'][0] + MASS * GRAVITY, (slots, 1))
    nominal = np.tile(reference['pos'][0], (slots, 1, 1))
    perturbation = np.array([np.random.default_rng(13201 + int(seed)).uniform(-.03, .03, 3)
                             if seed else np.zeros(3) for seed in repeats])
    scene.reset(nominal, reference['load'][0], hopf(thrust), perturbation)
    controller = IncrementalController(MASS, INERTIA, GRAVITY, np.repeat(modes, 3), CONTROL, thrust)
    controller.velocity = np.repeat(perturbation, 3, axis=0)
    rpm = np.sqrt(np.repeat(norm(thrust)[:, None] / (4 * ROTOR_MAX), 4, axis=1))
    torque = np.zeros_like(thrust)
    references = control_references(reference, slots)
    history = []
    last_velocity = np.zeros((slots, 3))
    last_drone_velocity = np.zeros_like(thrust)
    measured = np.tile(reference['force'][0], (slots, 1, 1))
    for index in range(len(times)):
        positions, rotation, velocity, rate, load_velocity = scene.state()
        if monitor is not None:
            update = monitor(index, times, positions)
            if update is not None:
                for key, values in update.items():
                    reference[key][index:] = values
                references = control_references(reference, slots)
        drone = positions[:, :3].reshape(-1, 3)
        load = positions[:, 3]
        cables = positions[:, :3] - load[:, None]
        lengths = norm(cables)
        directions = cables / lengths[..., None]
        control_reference = [values[index] for values in references]
        command = controller.command(drone, rotation, velocity, rate, thrust, torque, control_reference)
        motors = command @ UNMIX.T
        target = np.sqrt(np.clip(motors / ROTOR_MAX, 0., 1.))
        estimate = -controller.external_force().reshape(slots, 3, 3).sum(axis=1)[:, 2] / GRAVITY[2]
        reaction = (thrust - MASS * ((velocity - last_drone_velocity) / CONTROL + GRAVITY)).reshape(slots, 3, 3)
        tensions = (measured * directions).sum(axis=-1)
        residual = reaction.sum(axis=1) - masses[:, None] * ((load_velocity - last_velocity) / CONTROL + GRAVITY)
        last_velocity, last_drone_velocity = load_velocity.copy(), velocity.copy()
        tilt = np.arccos(rotation.as_matrix()[:, 2, 2].clip(-1., 1.)).reshape(slots, 3)
        separation = norm(positions[:, :3] - np.roll(positions[:, :3], 1, axis=1))
        history.append(np.column_stack((norm(load - reference['load'][index]),
            norm(drone - control_reference[0]).reshape(slots, 3), estimate, lengths.min(1), lengths.max(1),
            tensions.min(1), tensions.max(1), residual[:, 2], tilt.max(1), norm(rate).reshape(slots, 3).max(1),
            separation.min(1), norm(load_velocity), load[:, 2], norm(velocity).reshape(slots, 3).max(1),
            (motors != motors.clip(0., ROTOR_MAX)).reshape(slots, -1).any(1))))
        if index + 1 == len(times):
            break
        total = np.zeros_like(command)
        thrust.fill(0.)
        measured.fill(0.)
        for _ in range(SUBSTEPS):
            rpm += (1 - np.exp(-DT / MOTOR_TAU)) * (target - rpm)
            wrench = (rpm**2 * ROTOR_MAX) @ MIX.T
            actual, cable = scene.advance(wrench)
            thrust += actual / SUBSTEPS
            measured += cable / SUBSTEPS
            total += wrench / SUBSTEPS
        torque = total[:, 1:]
    return times, np.asarray(history)


def summarize(times, history, mass, hover):
    if not np.isfinite(history).all():
        raise ValueError('Nonfinite PhysX measurements')
    active = history[times >= 1.2] if hover else history[(times >= 1.2) & (times <= times[-1] - 1.2)]
    steady = history[-1000:]
    result = dict(load_rmse_m=np.sqrt(np.mean(active[:, 0]**2)),
                  drone_rmse_m=np.sqrt(np.mean(active[:, 1:4]**2)),
                  load_max_m=history[:, 0].max(), terminal_m=history[-1, 0],
                  mass_kg=steady[:, 4].mean() if hover else None,
                  max_length_error_m=np.abs(history[:, 5:7] - LENGTH).max(),
                  min_tension_N=history[1:, 7].min(), max_tension_N=history[1:, 8].max(),
                  balance_fraction=np.mean(np.abs(steady[:, 9])) / (mass * GRAVITY[2]),
                  max_tilt_rad=history[:, 10].max(), max_rate_rad_s=history[:, 11].max(),
                  min_separation_m=history[:, 12].min(), load_peak_m_s=history[:, 13].max(),
                  min_height_m=history[:, 14].min(), drone_peak_m_s=history[:, 15].max(),
                  saturation_fraction=history[:, 16].mean())
    return {key: None if value is None else float(value) for key, value in result.items()}
