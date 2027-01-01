"""Incremental flight control and bounded load sharing for a four-corner net."""

import math

import torch
from torch.nn.functional import normalize

from omni_drones.utils.torch import quaternion_to_rotation_matrix


def lateral_tether_offset(velocity, acceleration, gravity, length):
    tangent = normalize(velocity[..., :2], dim=-1)
    lateral = acceleration[..., :2] - (acceleration[..., :2] * tangent).sum(-1, keepdim=True) * tangent
    lateral = torch.where(velocity[..., :2].norm(dim=-1, keepdim=True) > 1e-3, lateral, 0.)
    direction = normalize(torch.cat((lateral, gravity.expand_as(lateral[..., :1])), dim=-1), dim=-1)
    return length * direction[..., :2]


def share_extension(relative, velocity, direction, taut):
    rate = (normalize(relative,dim=-1)*velocity).sum(-1).clamp(0.,.3)
    forecast = relative.norm(dim=-1)+.16*rate
    demand = (32.*(forecast-.098)).clamp(0.,.8)*taut
    margin = (32.*(.096-forecast)).clamp(0.,.6)*taut
    total = demand.sum(1,keepdim=True)
    capacity = margin.sum(1,keepdim=True)
    transfer = torch.minimum(total,capacity)
    share = margin/capacity.clamp_min(1e-6)-demand/total.clamp_min(1e-6)
    axis = normalize(direction.mean(1,keepdim=True),dim=-1)
    return (transfer*share)[...,None]*axis


def compliant_transfer(relative, velocity, taut, previous, step, period, stiffness, damping, limit):
    axis = normalize(relative,dim=-1)
    length = relative.norm(dim=-1)
    closing = (axis*velocity).sum(-1).clamp(0.,.55)
    release_time = period*previous/step
    horizon = (.045+.5*release_time).clamp(max=.14)
    predicted = length+closing*(horizon+damping/stiffness)
    margin = limit/stiffness-predicted
    demand = (-margin*55.).clamp(0.,1.8)*taut
    capacity = (margin*32.).clamp(0.,.8)*taut
    total = demand.sum(1,keepdim=True)
    reserve = capacity.sum(1,keepdim=True)
    transfer = torch.minimum(total,reserve)
    relief = axis*(demand*transfer/total.clamp_min(1.e-6))[...,None]
    receivers = capacity/reserve.clamp_min(1.e-6)
    return relief-receivers[...,None]*relief.sum(1,keepdim=True), predicted


def stretch_damping(relative, velocity, direction):
    rate = (normalize(relative,dim=-1)*velocity).sum(-1,keepdim=True)
    return (-4.*rate).clamp(-1.2,1.2)*direction


def separation_feedback(position, velocity):
    delta = position[:,:,None]-position[:,None,:]
    distance = delta.norm(dim=-1,keepdim=True)
    direction = delta/distance.clamp_min(1e-6)
    approach = ((velocity[:,:,None]-velocity[:,None,:])*direction).sum(-1,keepdim=True)
    forecast = distance+.22*approach.clamp(-.8,0.)
    return (direction*(12.*(.70-forecast)).clamp(0.,1.2)).sum(2)


class DualLoopINDI:
    def __init__(self, template, mass, inertia, allocation, maximum, gravity, period, nominal_load,
                 position_gain, velocity_gain, attitude_gain, rate_gain, response=1.):
        self.mass, self.inertia = mass, inertia
        self.allocation = allocation
        self.mixer = torch.linalg.inv(allocation)
        self.maximum = maximum
        self.gravity = gravity
        self.period = period
        self.response = response
        self.nominal = nominal_load.clone()
        self.position_gain, self.velocity_gain = position_gain, velocity_gain
        self.attitude_gain, self.rate_gain = attitude_gain, rate_gain
        self.alpha = 1 - math.exp(-2 * math.pi * 20 * period)
        self.force_alpha = 1 - math.exp(-2 * math.pi * 7 * period)
        self.previous_velocity = torch.zeros_like(template)
        self.previous_rate = torch.zeros_like(template)
        self.force_sum = torch.zeros_like(template)
        self.moment_sum = torch.zeros_like(template)
        self.force_bias = self.nominal.clone()
        self.moment_bias = torch.zeros_like(template)
        self.filtered_rate = torch.zeros_like(template)
        self.saturated = torch.zeros_like(template[..., 0], dtype=torch.bool)
        self.count = torch.zeros_like(template[..., :1])
        self.integral = torch.zeros_like(template)

    def reset(self, slots):
        for value in (self.previous_velocity, self.previous_rate, self.force_sum, self.moment_sum,
                      self.moment_bias, self.filtered_rate, self.saturated, self.count, self.integral):
            value[slots] = 0
        self.force_bias[slots] = self.nominal[slots]

    def record(self, force_world, moment_body):
        self.force_sum.add_(force_world)
        self.moment_sum.add_(moment_body)
        self.count.add_(1)

    def observe(self, rotation, velocity, omega_world):
        rotation_matrix = quaternion_to_rotation_matrix(rotation)
        rate = (rotation_matrix.transpose(-1, -2) @ omega_world[..., None])[..., 0]
        mean_force = self.force_sum / self.count.clamp_min(1)
        mean_moment = self.moment_sum / self.count.clamp_min(1)
        acceleration = (velocity - self.previous_velocity) / self.period
        angular_acceleration = (rate - self.previous_rate) / self.period
        valid = self.count > 0
        specific = mean_force / self.mass - acceleration - self.gravity
        torque = mean_moment - (angular_acceleration @ self.inertia.T)
        self.force_bias.lerp_(torch.where(valid, specific, self.nominal), self.force_alpha)
        limit = torque.new_tensor([.12, .12, .05])
        self.moment_bias.lerp_(torch.where(valid, torque.clamp(-limit, limit), 0.), self.force_alpha)
        self.filtered_rate.lerp_(rate, self.alpha)
        self.previous_velocity.copy_(velocity)
        self.previous_rate.copy_(rate)
        self.force_sum.zero_()
        self.moment_sum.zero_()
        self.count.zero_()
        return rotation_matrix

    def command(self, rotation, position_error, velocity_error, acceleration, yaw):
        specific = (self.gravity + self.nominal + self.response * (self.force_bias - self.nominal)
                    + acceleration + self.position_gain * position_error + self.velocity_gain * velocity_error)
        vertical = specific[..., 2:3].clamp_min(.5)
        horizontal = specific[..., :2]
        horizontal = horizontal * (vertical * math.tan(.95) / horizontal.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_max(1.)
        specific = torch.cat((horizontal, vertical), dim=-1)
        desired_up = normalize(specific, dim=-1)
        heading = torch.cat((yaw.cos(), yaw.sin(), torch.zeros_like(yaw)), dim=-1)
        desired_side = normalize(torch.linalg.cross(desired_up, heading), dim=-1)
        desired = torch.stack((torch.linalg.cross(desired_side, desired_up), desired_side, desired_up), dim=-1)
        error_matrix = rotation.transpose(-1, -2) @ desired
        error = .5 * (error_matrix - error_matrix.transpose(-1, -2))
        error = error[..., [2, 0, 1], [1, 2, 0]]
        self.integral.add_(self.period * error * ~self.saturated[..., None]).clamp_(-.25, .25)
        angular_acceleration = (self.attitude_gain * error - self.rate_gain * self.filtered_rate
                                + self.integral * error.new_tensor([0., 0., .4]))
        moment = angular_acceleration @ self.inertia.T + self.response * self.moment_bias
        collective = self.mass * (specific * rotation[..., 2]).sum(-1, keepdim=True)
        forces = torch.cat((moment, collective), dim=-1) @ self.mixer.T
        self.saturated.copy_(((forces < 0) | (forces > self.maximum)).any(-1))
        return 2 * torch.minimum(forces.clamp_min(0.), self.maximum) / self.maximum - 1


def reserve_unload(base,direction,previous,step,rope_weight,maximum):
    required = (previous-step).clamp_min(0.)+rope_weight
    total = base+required[...,None]*direction
    scale = (maximum/total.norm(dim=-1,keepdim=True).clamp_min(1.e-6)).clamp_max(1.)
    return base+total*(scale-1.)


class CornerAllocator:
    def __init__(self, template, period, limit, rate=18., regularization=.12, iterations=14):
        self.previous = torch.zeros_like(template[..., 0])
        self.limit, self.step = limit, rate * period
        self.regularization, self.iterations = regularization, iterations

    def reset(self, slots):
        self.previous[slots] = 0.

    def solve(self, arms, direction, force, moment, available, taut, prior=None):
        matrix = torch.cat((direction, torch.linalg.cross(arms, direction)), dim=-1).transpose(-1, -2)
        weight = arms.new_tensor([.7, .7, 3., 1.4, 1.4, .25])
        weighted = matrix * weight[:, None]
        transpose = weighted.transpose(-1, -2)
        target = torch.cat((force, moment), dim=-1) * weight
        gram = transpose @ weighted
        gram.diagonal(dim1=-1, dim2=-2).add_(self.regularization)
        balanced = (force[..., 2:3] / direction[..., 2].sum(-1, keepdim=True).clamp_min(.5)).clamp_min(0.)
        if prior is not None:
            balanced = prior
        rhs = (transpose @ target[..., None])[..., 0] + self.regularization * balanced
        upper = torch.minimum((self.previous + self.step), available.clamp(0., self.limit)) * taut
        lower = torch.minimum((self.previous - self.step).clamp_min(0.), upper)
        scale = gram.abs().sum(-1).amax(-1, keepdim=True).reciprocal()
        result = self.previous.clamp(lower, upper)
        search = result
        for iteration in range(self.iterations):
            updated = (search - scale * ((gram @ search[..., None])[..., 0] - rhs)).clamp(lower, upper)
            search = updated + (iteration / (iteration + 3)) * (updated - result)
            result = updated
        self.previous.copy_(result)
        achieved = (matrix @ result[..., None])[..., 0]
        residual = (achieved[..., :3] - force).norm(dim=-1)
        unavailable = (available < 0).any(-1) | ~taut.any(-1) | (residual > .65 * force.norm(dim=-1).clamp_min(.5))
        return result, residual, unavailable


class PredictiveAllocator(CornerAllocator):
    limit_unload_rate = False

    def forecast_ceiling(self, available, predicted):
        if self.limit_unload_rate:
            predicted = torch.maximum(predicted,self.previous-self.step)
        return torch.minimum(available,predicted.clamp_min(0.))

    def forecast(self, arms, direction, force, moment, available, taut, prior, relative, velocity):
        length = relative.norm(dim=-1)
        rate = (normalize(relative,dim=-1)*velocity).sum(-1)
        predicted = length+.08*rate.clamp_min(0.)
        upper = self.forecast_ceiling(available,self.limit-20.*(predicted-.09).clamp_min(0.))
        conflict = (self.previous-self.step > upper) | (~taut & (self.previous > self.step))
        reference = .75*prior+.25*self.previous
        target, residual, fallback = self.solve(arms,direction,force,moment,upper,taut,reference)
        mapping = torch.cat((direction,torch.linalg.cross(arms,direction)),dim=-1)*taut[...,None]
        singular = torch.linalg.svdvals(mapping)
        rank = (singular > .01*singular[:,:1].clamp_min(1e-6)).sum(-1)
        moment_error = moment-(mapping[...,3:]*target[...,None]).sum(1)
        degraded = fallback | conflict.any(1) | (rank < 3) | (moment_error.norm(dim=-1)>.1)
        return target, residual, degraded, moment_error, predicted


class WrenchAllocator(PredictiveAllocator):
    def forecast(self, arms, direction, force, moment, available, taut, prior, relative, velocity):
        rate = (normalize(relative, dim=-1) * velocity).sum(-1).clamp(0., .3)
        extension = relative.norm(dim=-1) + .16 * rate
        overload = (extension - .098).clamp_min(0.) * taut
        slack = (.096 - extension).clamp_min(0.) * taut
        available_slack = slack.sum(-1, keepdim=True)
        redistributed = slack * (overload.sum(-1, keepdim=True) / available_slack.clamp_min(1e-6)).clamp_max(1.)
        internal = (24. * (redistributed - overload)).clamp(-.6, .6)
        constrained = self.forecast_ceiling(available,self.limit - 30. * overload)
        reference = (prior + internal).clamp(0., self.limit)
        return super().forecast(arms, direction, force, moment, constrained, taut, reference, relative, velocity)
