"""Causal marker, IMU and actuator observations for preloaded net transport."""

from collections import deque
from math import pi

import torch
from torch.nn.functional import normalize


class PayloadObserver:
    columns = ['mass_kg', 'raw_mass_kg', 'extension_mass_kg', 'mass_weight',
               'offset_x', 'offset_y', 'velocity_x', 'velocity_y', 'bank_x', 'bank_y',
               'marker_outage', 'auxiliary_age_s', 'empty_bias_kg']
    period = .008

    def __init__(self, mode, identifiers, flight, group, horizon, substeps, stress='none', known=None):
        if mode not in ('S0', 'S1', 'S2', 'S3', 'S4') or (known is not None) != (mode == 'S1'):
            raise ValueError('Only the known-parameter group S1 takes object parameters')
        if stress not in ('none', 'bias', 'occlusion') or flight.period != self.period:
            raise ValueError('Invalid sensor stress or marker clock')
        self.mode, self.stress = mode, stress
        self.body_mass, self.maximum = flight.mass, flight.maximum
        self.gravity = flight.gravity
        self.net_mass = (group.n_nodes - 4) * group.node_mass + 4 * group.corner_mass
        self.suspended = self.net_mass + 4 * group.rope_links * group.rope_link_mass
        self.stiffness, self.damping = group.attachment_stiffness, group.attachment_damping
        self.alpha = 1 - (1 - .43) ** (1 / substeps)
        self.decay = -torch.log1p(self.gravity.new_tensor(-self.alpha))
        self.throttle = self.maximum.new_empty((len(identifiers), 4, 4))
        self.known = known
        samples = []
        for identifier in identifiers:
            generator = torch.Generator().manual_seed(int(identifier) + 390001)
            samples.append(torch.randn(horizon + 375, 21, 3, generator=generator))
        self.noise = torch.stack(samples, dim=1).to(self.gravity)
        time = (torch.arange(33, dtype=torch.float64) - 34.) * self.period
        frequency = 2 * pi * 1.75
        basis = torch.stack((torch.ones_like(time), time, (frequency * time).sin() / frequency,
                             (frequency * time).cos()), 1)
        self.rate_kernel = torch.linalg.pinv(basis)[1:3].sum(0).to(self.gravity)
        self.reset()

    def reset(self):
        count = len(self.throttle)
        self.tick, self.age = 0, -1.
        self.loaded_tick = 0
        self.packets = deque(maxlen=3)
        self.corner_history = deque(maxlen=len(self.rate_kernel))
        self.auxiliary = deque(maxlen=7)
        self.throttle.copy_((self.body_mass * self.gravity[2] / self.maximum.sum()).sqrt())
        self.initialized = False
        self.imu_velocity = self.gravity.new_zeros((count, 4, 3))
        self.last_velocity = torch.zeros_like(self.imu_velocity)
        self.mass = self.gravity.new_full((count,), .2)
        self.empty_bias = torch.zeros_like(self.mass)
        self.empty_weight = torch.zeros_like(self.mass)
        self.weight = torch.zeros_like(self.mass)
        self.weighted = torch.zeros_like(self.mass)
        self.offset = self.gravity.new_zeros((count, 2))
        self.moment_offset = torch.zeros_like(self.offset)
        self.marker_offset = torch.zeros_like(self.offset)
        self.rate = torch.zeros_like(self.offset)
        self.bank = torch.zeros_like(self.offset)
        self.sag = torch.zeros_like(self.mass)
        self.sag_samples = 0
        self.metrics = self.gravity.new_zeros((count, len(self.columns)))

    def rotor_force(self, commands):
        target = ((commands + 1) * .5).clamp(0., 1.).sqrt()
        delta = self.throttle - target
        square = target.square() + self.alpha / self.decay * (2 * target * delta + (1 - .5 * self.alpha) * delta.square())
        self.throttle.lerp_(target, self.alpha)
        return square.clamp(0., 1.) * self.maximum

    def sample(self, markers, acceleration, command, conditioning):
        self.imu_velocity.add_((acceleration + .020 * self.noise[self.tick, :, 17:21]) * self.period)
        self.packets.append((markers + .002 * self.noise[self.tick, :, :16], self.imu_velocity.clone()))
        self.outage = self.stress == 'occlusion' and not conditioning and 190 <= self.loaded_tick % 250 < 200
        self.tick += 1
        if len(self.packets) < 3:
            self.position = command
            return False
        measured, delayed_velocity = self.packets[0]
        if self.stress == 'bias':
            measured[:, 4, 2] += .004
        body = measured[:, :4]
        relative = measured[:, 4:] - body.repeat(1, 3, 1)
        if not self.initialized:
            self.position = body + .016 * delayed_velocity
            self.relative = relative
            self.relative_rate = torch.zeros_like(relative)
            self.initialized = True
        else:
            self.position = self.position + .5 * self.period * (self.imu_velocity + self.last_velocity)
            self.relative = self.relative + self.period * self.relative_rate
            if not self.outage:
                current = body + .008 * (self.imu_velocity + delayed_velocity)
                innovation = current - self.position
                self.position.add_(.16 * innovation)
                self.imu_velocity.add_(.27 * innovation)
                innovation = relative - self.relative
                self.relative.add_(.43 * innovation)
                self.relative_rate.add_(.085 / self.period * innovation)
        self.last_velocity.copy_(self.imu_velocity)
        points = self.relative + .016 * self.relative_rate + self.position.repeat(1, 3, 1)
        self.endpoint, self.corners, inner = points.split(4, dim=1)
        tip_rate, corner_rate, inner_rate = self.relative_rate.split(4, dim=1)
        if self.outage:
            self.corner_history.clear()
        else:
            self.corner_history.append(relative[:, 4:8, :2])
        self.corner_velocity = self.imu_velocity + corner_rate
        if len(self.corner_history) == self.corner_history.maxlen:
            history = torch.stack(tuple(self.corner_history))
            velocity = (history * self.rate_kernel[:, None, None, None]).sum(0)
            self.corner_velocity[..., :2] += (velocity - corner_rate[..., :2]).clamp(-.4, .4)
        self.extension = self.corners - self.endpoint
        self.extension_rate = corner_rate - tip_rate
        self.center = (.48 * self.corners + .52 * inner).mean(1)
        self.velocity = (self.imu_velocity + .48 * corner_rate + .52 * inner_rate).mean(1)
        return True

    def weigh(self, flight, conditioning, omega):
        raw = flight.force_bias[..., 2].sum(-1) * self.body_mass / self.gravity[2] - self.suspended
        self.raw = raw - self.empty_bias
        if not conditioning:
            self.loaded_tick += 1
        if conditioning and not 250 <= self.tick <= 375:
            return
        if not conditioning and not 400 <= self.loaded_tick <= 625:
            return
        rate = omega.norm(dim=-1).amax(1)
        stable = (~flight.saturated.any(1) & (rate < 3.) & torch.isfinite(raw) & (raw.abs() < .75))
        confidence = torch.where(stable, ((3. - rate) / 1.8).clamp(.15, 1.), 0.)
        if conditioning:
            self.empty_weight.add_(confidence)
            residual = torch.where(stable, raw - self.empty_bias, 0.)
            self.empty_bias.add_(confidence * residual / self.empty_weight.clamp_min(.15))
        elif self.mode in ('S2', 'S3', 'S4'):
            weight = confidence * (.1 if self.loaded_tick <= 500 else 1.)
            self.weight.add_(weight)
            self.weighted.add_(weight * torch.where(stable, self.raw, 0.))
            estimate = (self.weighted / self.weight.clamp_min(1.)).clamp(.1, .3)
            self.mass.lerp_(torch.where(stable & (self.weight >= 5.), estimate, self.mass), .10)

    def compensate(self, flight, conditioning):
        if conditioning:
            return
        if self.mode == 'S1':
            self.mass.copy_(self.known[0])
        flight.nominal[..., 2] = (self.suspended + self.mass[:, None]) * self.gravity[2] / (4 * self.body_mass)

    def motion_preview(self):
        if self.mode != 'S4' or self.loaded_tick != 625:
            raise ValueError('Only use S4 estimates after weighing')
        return ((.043 + .18 * (self.mass - .2)) / self.period).round().long().clamp(3, 8)

    def curvature_gain(self):
        if self.mode != 'S4' or self.sag_samples < 80:
            raise ValueError('Insufficient stable marker samples for bend correction')
        return ((self.sag - .885) * .25).clamp(0., .022)

    def auxiliary_offset(self, position, normal):
        if self.mode != 'S3':
            raise ValueError('Object positions are reserved for S3')
        self.auxiliary.append((position.clone(), self.center, normal.clone()))
        tick = self.loaded_tick - 1
        if len(self.auxiliary) < (6 if tick % 5 == 0 else 7) or tick % 5 not in (0, 3):
            if self.age >= 0.:
                self.age += self.period
            return None
        if tick % 5 == 0:
            payload, center, axis = self.auxiliary[-6]
            self.age = .04
        else:
            payload, center, axis = [(.5 * (first + second)) for first, second in zip(self.auxiliary[-7], self.auxiliary[-6])]
            self.age = .044
        offset = payload + .01 * self.noise[self.tick - 1, :, 16] - center
        return offset[:, :2] - offset[:, 2:] * axis[:, :2] / axis[:, 2:].clamp_min(.5)

    def estimate_offset(self, normal, reference, force, payload_position, estimate=None):
        if self.mode == 'S3':
            observed = self.auxiliary_offset(payload_position, normal)
            if observed is not None:
                innovation = observed.clamp(-.24, .24) - self.offset
                self.offset.add_(.02 / .095 * innovation)
                self.rate.lerp_(innovation / .095, .02 / .11)
            return
        if self.outage:
            return
        arms = self.corners - self.center[:, None]
        net_arm = .1 * arms.mean(1)
        specific = self.gravity + reference[:, 2]
        moment = torch.linalg.cross(arms, force).sum(1) - self.net_mass * torch.linalg.cross(net_arm, specific)
        vertical = specific[:, 2:].clamp_min(4.)
        slope = normal[:, :2] / normal[:, 2:].clamp_min(.5)
        mass = self.mass if estimate is None else estimate
        lever = torch.stack((-moment[:, 1], moment[:, 0]), 1) / (mass[:, None] * vertical)
        lever -= .14 * (specific[:, :2] / vertical - slope)
        center_to_rim = arms.mean(1) / .52
        projected = center_to_rim[:, 2:] * slope - center_to_rim[:, :2]
        self.moment_offset.lerp_(lever.clamp(-.6, .6), self.period / .095)
        self.marker_offset.lerp_(projected, self.period / .035)
        fused = (.55 * self.marker_offset + .06 * self.moment_offset).clamp(-.24, .24)
        self.rate.lerp_((fused - self.offset) / self.period, self.period / .11)
        self.offset.copy_(fused)

    def trim(self, normal, reference, payload_position=None):
        if (payload_position is not None) != (self.mode == 'S3'):
            raise ValueError('Only S3 receives an auxiliary payload position')
        arms = self.corners - self.center[:, None]
        if 500 < self.loaded_tick <= 625 and not self.outage:
            self.sag_samples += 1
            self.sag.lerp_(arms[..., 2].mean(1) / .52, 1. / self.sag_samples)
        force = -self.stiffness * self.extension - self.damping * self.extension_rate
        extension_mass = force[..., 2].sum(-1) / self.gravity[2] - self.net_mass
        if self.mode in ('S1', 'S3', 'S4'):
            self.estimate_offset(normal, reference, force, payload_position)
            tangent = normalize(reference[:, 1, :2], dim=-1)
            braking = (-(reference[:, 2, :2] * tangent).sum(1, keepdim=True) / 2.).clamp(0., 1.)
            preview = self.offset + (.12 + .10 * braking) * self.rate.clamp(-.3, .3)
            limit = .034
            if self.mode == 'S1':
                _, half, spheres = self.known
                limit = (.034 * .2 / half[:, 0, :2].mean(1, keepdim=True)) * torch.where(spheres, 1.15, 1.)
            self.bank.lerp_((.30 * preview).clamp(-limit, limit), .09)
        self.metrics = torch.cat((self.mass[:, None], self.raw[:, None], extension_mass[:, None], self.weight[:, None],
                                  self.offset, self.rate, self.bank, torch.full_like(self.mass[:, None], float(self.outage)),
                                  torch.full_like(self.mass[:, None], self.age), self.empty_bias[:, None]), 1)
        gain = min(1., max(0., (self.loaded_tick - 400) / 125.))
        differential = ((arms[:, :, :2] - arms[:, :, :2].mean(1, keepdim=True)) * self.bank[:, None]).sum(-1)
        return gain * (differential.clamp(-.035, .035) + .115 * (self.mass[:, None] - .2))
