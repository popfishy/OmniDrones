"""Release and scoring state for the inert cube experiment."""

import torch


def release_update(released, force, valid, threshold):
    first = valid & ~released & (force.norm(dim=-1) >= threshold)
    released.logical_or_(first)
    return first


def high_speed_success(success, speed, limit):
    return success & (speed > limit)


class SupportSegment:
    def __init__(self, slots):
        self.active = torch.zeros_like(slots, dtype=torch.bool)
        self.steps = torch.zeros_like(slots, dtype=torch.long)
        self.recovery_steps = self.steps.clone()
        self.transport = torch.zeros_like(slots)
        self.baseline = slots.new_zeros((len(slots), 2))
        self.peak = torch.zeros_like(slots)
        self.transport_credit = torch.zeros_like(slots)
        self.support_credit = torch.zeros_like(slots)
        self.interruptions = self.steps.clone()

    def reset(self, ids):
        for value in vars(self).values():
            value[ids] = 0

    def update(self, active, coordinates, advances):
        entering = active & ~self.active
        self.interruptions += self.active & ~active
        self.baseline.copy_(torch.where(entering[:, None], coordinates, self.baseline))
        self.baseline.masked_fill_(~active[:, None], 0.)
        forward = (coordinates - self.baseline).amin(dim=-1).clamp_min(0.)
        self.transport.copy_(torch.where(active, forward, 0.))
        self.steps.copy_(torch.where(active, self.steps + advances, 0))
        self.recovery_steps.masked_fill_(~active, 0)
        self.peak.copy_(torch.where(active, self.peak, 0.))
        self.active.copy_(active)

    def recover(self, eligible, steps):
        self.recovery_steps.copy_(torch.where(self.active & eligible, self.recovery_steps + steps, 0))

    def credit(self, dt, support_goal, distance_goal, improved):
        segment_progress = (self.transport / distance_goal).clamp_max(1.)
        segment_time = (self.steps * dt / support_goal).clamp_max(1.)
        if improved:
            delta = torch.minimum((segment_progress - self.peak).clamp_min(0.), 1. - self.transport_credit)
        else:
            delta = (segment_progress - self.transport_credit).clamp_min(0.)
        self.peak.copy_(torch.maximum(self.peak, segment_progress))
        support = (segment_time - self.support_credit).clamp_min(0.)
        self.transport_credit.add_(delta).clamp_max_(1.)
        self.support_credit.add_(support).clamp_max_(1.)
        return 4. * support, 4. * delta
