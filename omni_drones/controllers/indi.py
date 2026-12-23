"""Batched three-axis incremental inversion; all accelerations in world SI units."""

import numpy as np
from scipy.spatial.transform import Rotation


def hopf(thrust):
    axis = thrust / np.maximum(np.linalg.norm(thrust, axis=-1, keepdims=True), 1e-9)
    if np.any(axis[..., 2] < -.99999):
        raise ValueError('Thrust direction outside the upper Hopf chart')
    return Rotation.from_quat(np.column_stack((-axis[:, 1], axis[:, 0], np.zeros(len(axis)), 1 + axis[:, 2])))


def feedforward(acceleration, step):
    frames = hopf(acceleration.reshape(-1, 3)).as_matrix().reshape(*acceleration.shape, 3)
    rate = frames.swapaxes(-1, -2) @ np.gradient(frames, step, axis=0)
    omega = .5 * (rate - rate.swapaxes(-1, -2))[..., [2, 0, 1], [1, 2, 0]]
    return omega, np.gradient(omega, step, axis=0)


class IncrementalController:
    def __init__(self, mass, inertia, gravity, modes, step, initial_thrust):
        self.mass = mass
        self.inertia = inertia
        self.gravity = gravity
        self.step = step
        self.indi = np.asarray(modes)[:, None] == 'P2'
        self.geometric = np.asarray(modes)[:, None] == 'P0'
        self.alpha = 1 - np.exp(-2 * np.pi * 20 * step)
        self.velocity = np.zeros_like(initial_thrust)
        self.omega = np.zeros_like(initial_thrust)
        self.filtered_rate = np.zeros_like(initial_thrust)
        self.integral = np.zeros_like(initial_thrust)
        self.specific = initial_thrust.copy() / mass
        self.torque_bias = np.zeros_like(initial_thrust)

    def command(self, position, attitude, velocity, omega, thrust, torque, reference):
        desired, speed, acceleration, cable, rate, angular_acc = reference
        measured_acc = (velocity - self.velocity) / self.step
        measured_alpha = (omega - self.omega) / self.step
        self.velocity = velocity.copy()
        self.omega = omega.copy()
        self.filtered_rate += self.alpha * (omega - self.filtered_rate)
        self.specific += self.alpha * (thrust / self.mass - measured_acc - self.specific)
        self.torque_bias += self.alpha * (torque - self.inertia * measured_alpha - self.torque_bias)
        feedback = (desired - position) * [12., 12., 3.] + (speed - velocity) * [4., 4., 2.]
        bias = np.where(self.geometric, self.gravity, self.gravity + cable / self.mass)
        target = acceleration + feedback + np.where(self.indi, self.specific, bias)
        error = attitude.inv() * hopf(target)
        rate_error = error.apply(rate) - self.filtered_rate
        self.integral = np.clip(self.integral + self.step * rate_error, -1., 1.)
        alpha = (error.as_rotvec() * [70., 100., 19.] + rate_error * [10., 12., 3.]
                 + self.integral * [0., 0., .3] + error.apply(angular_acc))
        gyro = np.cross(omega, omega * self.inertia)
        moment = alpha * self.inertia + np.where(self.indi, self.torque_bias, gyro)
        return np.column_stack((self.mass * np.linalg.norm(target, axis=1), moment))

    def external_force(self):
        return self.mass * (self.gravity - self.specific)
