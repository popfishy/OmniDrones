"""Numerical interface to the author's MINCO trajectory and independent checks."""

from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from scipy.interpolate import PPoly
import yaml

from research.marts.build import CACHE


GRAVITY = np.array([0., 0., 9.81])
MASS = .320
LENGTH = 1.2
INERTIA = np.array([4.463, 4.725, 5.340]) * 1e-4
AZIMUTH = np.arange(3) * 2 * np.pi / 3


def norm(vector):
    return np.linalg.norm(vector, axis=-1)


def paper_config(mass, weight=2000.):
    params = yaml.safe_load((CACHE / 'lib/config/config.yaml').read_text())
    scale = mass * GRAVITY[2] / (3 * np.cos(params['InifinAngT'][0] * np.pi))
    params.update(MassQ=MASS, MassL=mass, GravAcc=9.81, CableLength=LENGTH,
                  J=INERTIA.tolist(), MaxVelMagQ=6., MaxThrust=30., MaxTheta=1/np.pi,
                  MinT=float(.24 / scale), MaxT=float(2.4 / scale), WeightT=weight,
                  PosOffset=[0., 0., 0.], ChiVec=[10000., 1000., 1000000.],
                  logging={'verbose': False})
    return params


class Plan:
    def __init__(self, rows, params, elapsed):
        count = params['DroneNum']
        data = rows.reshape(count + 1, -1, 25)
        durations = data[0, :, 0]
        if not (np.isfinite(data).all() and (durations > 0).all() and
                np.allclose(data[:, :, 0], durations)):
            raise ValueError('Invalid or asynchronous MINCO output')
        self.params = params
        self.elapsed = elapsed
        self.rows = rows
        self.scale = params['MassL'] * params['GravAcc'] / (count * np.cos(params['InifinAngT'][0] * np.pi))
        coefficients = data[:, :, 1:].reshape(count + 1, -1, 8, 3).transpose(2, 1, 0, 3)
        self.curve = PPoly(coefficients, np.r_[0., durations.cumsum()])
        self.duration = self.curve.x[-1]

    def sample(self, seconds):
        times = np.clip(np.atleast_1d(seconds), 0., self.duration)
        states, rates, accelerations = (self.curve(times, order) for order in range(3))
        theta, phi, relative = states[:, 1:].transpose(2, 0, 1)
        phi = phi + np.arange(phi.shape[1]) * 2 * np.pi / phi.shape[1]
        sine, cosine = np.sin(theta), np.cos(theta)
        radial = np.stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)), axis=-1)
        tangent = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), axis=-1)
        vertical = np.array([0., 0., 1.])
        direction = sine[..., None] * radial + cosine[..., None] * vertical
        polar = cosine[..., None] * radial - sine[..., None] * vertical
        polar_rate, az_rate = rates[:, 1:, 0:1], rates[:, 1:, 1:2]
        derivative = polar_rate * polar + az_rate * sine[..., None] * tangent
        second = (accelerations[:, 1:, 0:1] * polar - polar_rate**2 * direction
                  + (accelerations[:, 1:, 1:2] * sine[..., None]
                     + 2 * polar_rate * az_rate * cosine[..., None]) * tangent
                  - az_rate**2 * sine[..., None] * radial)
        length = self.params['CableLength']
        return dict(load=states[:, 0], load_vel=rates[:, 0], load_acc=accelerations[:, 0],
                    pos=states[:, :1] + length * direction, vel=rates[:, :1] + length * derivative,
                    acc=accelerations[:, :1] + length * second, direction=direction,
                    force=direction * (relative * self.scale)[..., None])

    def audit(self):
        times = np.linspace(0., self.duration, int(np.ceil(self.duration * 1000)) + 1)
        reference = self.sample(times)
        gravity = np.array([0., 0., self.params['GravAcc']])
        balance = reference['force'].sum(axis=1) - self.params['MassL'] * (reference['load_acc'] + gravity)
        thrust = reference['acc'] + gravity + reference['force'] / self.params['MassQ']
        axis = thrust / norm(thrust)[..., None]
        quaternion = np.stack((-axis[..., 1], axis[..., 0], np.zeros_like(axis[..., 2]), 1 + axis[..., 2]), axis=-1)
        quaternion /= norm(quaternion)[..., None]
        body_rate = 2 * norm(np.gradient(quaternion, times, axis=0))
        angles = self.curve(times)[:, 1:]
        tension = angles[..., 2] * self.scale
        knots = self.curve.x[1:-1]
        jump = max(np.abs(self.curve(knots, order) - self.curve(np.nextafter(knots, 0), order)).max(initial=0.)
                   for order in range(3))
        first, second = np.triu_indices(self.params['DroneNum'], 1)
        stats = dict(seconds=self.duration, planner_ms=self.elapsed * 1000,
                     max_speed=norm(reference['load_vel']).max(), max_acc=norm(reference['load_acc']).max(),
                     max_drone_speed=norm(reference['vel']).max(), max_balance_N=norm(balance).max(),
                     max_tilt=np.arccos(axis[..., 2].clip(-1, 1)).max(), max_thrust=norm(thrust).max(),
                     min_tension=tension.min(), max_tension=tension.max(), max_theta=angles[..., 0].max(),
                     min_theta=angles[..., 0].min(), max_rate=body_rate.max(),
                     max_azimuth_deviation=np.abs(angles[..., 1]).max(), max_c2_jump=jump,
                     min_distance=norm(reference['pos'][:, first] - reference['pos'][:, second]).min())
        return {key: float(value) for key, value in stats.items()}


def plan(points=None, params=None, boundary=None):
    if params is None:
        params = yaml.safe_load((CACHE / 'lib/config/config.yaml').read_text())
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        if boundary is not None:
            np.savetxt(folder / 'boundary.txt', np.asarray(boundary).reshape(4, 3 + 3 * params['DroneNum']))
        (folder / 'config.yaml').write_text(yaml.safe_dump(params))
        command = [CACHE / 'export']
        if points is None:
            command += ['1', 'config.yaml']
        else:
            (folder / 'points.yaml').write_text(yaml.safe_dump({'waypoints': np.asarray(points).tolist()}))
            command += ['0', 'points.yaml', 'config.yaml']
        start = time.perf_counter()
        result = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=45)
        elapsed = time.perf_counter() - start
        output = folder / 'coefficients.txt'
        if result.returncode or not output.is_file() or not output.stat().st_size:
            raise RuntimeError(f'MINCO failed ({result.returncode}): {result.stdout[-500:]} {result.stderr[-500:]}')
        return Plan(np.loadtxt(output), params, elapsed)


def violations(stats):
    limits = {'max_drone_speed': 6., 'max_tilt': 1.05, 'max_thrust': 30., 'max_rate': 2.7,
              'max_theta': 1., 'max_tension': 2.4, 'max_azimuth_deviation': np.pi / 3,
              'max_balance_N': .10, 'max_c2_jump': 1e-6}
    minima = {'min_distance': 1.2, 'min_tension': .24, 'min_theta': 0.}
    return ([key for key, limit in limits.items() if not stats[key] <= limit] +
            [key for key, limit in minima.items() if not stats[key] >= limit])


def transport(mass=.2, weight=525., points=None, angle=.275, dense=False):
    params = paper_config(mass, weight)
    scale = mass * 9.81 / (3 * np.cos(params['InifinAngT'][0] * np.pi))
    params.update(MaxTheta=angle, MinT=max(.55, float(.26 / scale)), MaxT=min(1.85, float(2.3 / scale)),
                  RelCostTol=.00001, MinDistance=1.28)
    if dense:
        params.update(DisBetweenWaypoints=1.5, MinDistance=1.32, MinT=.68, MaxT=2.3)
    return plan(points if points is not None else [[0, 0, 2], [3, 0, 2], [6, 0, 2]], params)
