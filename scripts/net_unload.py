"""Bounded tip feedback shared by slow pickup and fast interception."""

import torch


def unload(tip, previous, elapsed, released, gains, period):
    rate = ((tip - previous) / period).clamp(-.3, .3)
    previous.copy_(tip)
    predicted = tip + .04 * rate
    bias = predicted - predicted.mean(dim=1, keepdim=True)
    command = (110 * (predicted - .084).clamp_min(0.) + 55 * bias) * gains[:, None]
    gate = released * ((1.3 - elapsed) / .4).clamp(0., 1.)
    return torch.minimum(command.clamp_min(-1.), 3. * gains[:, None]) * gate[:, None]
