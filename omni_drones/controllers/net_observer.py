"""Disturbance observer for the four-carrier transfer baseline."""

import numpy as np
import torch


class Observer:
    def __init__(self, env):
        self.env = env
        self.previous = torch.zeros_like(env.formation)
        self.thrust = torch.zeros_like(env.formation)
        self.disturbance = env.load_acceleration.clone()
        self.last = torch.zeros_like(env.formation)
        self.fraction = 1 - np.exp(-2 * np.pi * 5 * env.control_dt)

    def record(self):
        env = self.env
        self.thrust += env.drone.up * env.drone.thrusts[..., 2].sum(-1, keepdim=True) / env.substeps

    def estimate(self):
        env = self.env
        velocity = env.drone.get_velocities(clone=True)[..., :3]
        observed = self.thrust / env.controller.mass - (velocity - self.previous) / env.control_dt
        observed[..., 2] -= 9.81
        valid = env.progress_buf[:, None, None] > 0
        self.disturbance.lerp_(torch.where(valid, observed, env.load_acceleration), self.fraction)
        self.previous.copy_(velocity)
        self.thrust.zero_()
        return self.disturbance - env.load_acceleration

    def correction(self, mode):
        change = self.estimate()
        collective = change.mean(1, keepdim=True)
        differential = change - collective
        if mode == 'collective':
            change = collective.expand_as(change)
        elif mode == 'coordinated':
            change = collective + .35 * differential
        self.last.lerp_(change.clamp(-1., 1.), .2)
        return self.last * .5
