"""Causal, bounded high-slip response for the four carrier acceleration commands."""

import torch


SLIP = dict(balance=90., lead=.05, drop=5., duration=.42, start=.056, ramp=.16, adaptive=True)


class SlipFeedback:
    def __init__(self, template, controls, period):
        self.period = period
        self.previous = template.new_zeros((len(controls), 4))
        self.slip = template.new_zeros(len(controls))
        for key, default in dict(duration=.32, start=0., ramp=.08, balance=0., lead=0., late=0., damp=0.,
                                 advance=0., adaptive=False).items():
            setattr(self, key, template.new_tensor([item.get(key, default) for item in controls]))
        self.vertical = template.new_tensor([[item.get('pitch', 0.) * sign - item.get('drop', 0.)
                                              for sign in (-1, 1, -1, 1)] for item in controls])

    def reset(self, ids):
        self.previous[ids] = 0.
        self.slip[ids] = 0.

    def apply(self, command, elapsed, released, velocity_gap, tip):
        window = (released & (elapsed >= self.start)) * ((self.duration - elapsed) / self.ramp).clamp(0., 1.)
        measure = released & (elapsed >= .032) & (elapsed < .088)
        self.slip.copy_(torch.where(measure, self.slip.lerp(velocity_gap, .45), self.slip))
        need = torch.where(self.adaptive.bool(), ((self.slip - 1.65) / 1.2).clamp(0., 1.), 1.)
        command[..., 2] += self.vertical * (window * need)[:, None]
        command[..., 0] += self.advance[:, None] * window[:, None]
        relative = tip - tip.mean(1, keepdim=True)
        prediction = relative + self.lead[:, None] * (relative - self.previous) / self.period
        self.previous.copy_(relative)
        response = (prediction * self.balance[:, None]).clamp(-4., 4.)
        command[..., 2] -= response * ((released & (elapsed < 3.5)) * need)[:, None]
        late = (released & (elapsed >= .46) & (elapsed < 4.)) * (1 - need)
        command[..., 2] -= (prediction * self.late[:, None]).clamp(-2., 2.) * late[:, None]
        overload = (tip - .085).clamp_min(0.) * self.damp[:, None]
        command[..., 2] -= overload.clamp_max(2.) * released[:, None]
