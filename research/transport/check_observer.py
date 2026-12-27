"""Replay delayed transport markers on development traces without running PhysX."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import numpy as np
from torch.nn.functional import normalize

from omni_drones.controllers.payload_observer import PayloadObserver


@torch.no_grad()
def compare(folder):
    config = json.loads((folder / 'config.json').read_text())
    split = config.get('payload_split')
    if split not in ('check', 'develop') and not (split is None and 7450000 <= config['base'] < 7460000):
        raise ValueError('Observer diagnostics accept only calibration or development scenes')
    if config['mode'] != 'loaded' or config['attachment_profile'] != 'D' or config['net'] != 'msd':
        raise ValueError('Expected a D-profile loaded MSD flight')
    with np.load(folder / 'trace.npz') as archive:
        data = torch.from_numpy(archive['data'])
        origins = torch.from_numpy(archive['origins'])
    count = data.shape[1]
    if len(data) <= 625:
        raise ValueError('Missing flight data after the weighing interval')
    flight = SimpleNamespace(mass=torch.tensor(2.), period=.008, maximum=torch.full((4,), 14.),
                             gravity=torch.tensor([0., 0., 9.81]))
    group = SimpleNamespace(n_nodes=36, node_mass=.01, corner_mass=.02, rope_links=12,
                            rope_link_mass=.01, attachment_stiffness=30., attachment_damping=.61)
    observer = PayloadObserver('S4', range(config['base'], config['base'] + count), flight, group,
                               len(data), 8 // config['ms'], config.get('sensor_stress', 'none'))
    if config.get('observer') in ('S2', 'S3', 'S4'):
        with np.load(folder / 'observer.npz') as observations:
            observer.mass.copy_(torch.from_numpy(observations['data'][624, :, list(observations['columns']).index('mass_kg')]))
    markers = data[..., 96:204].reshape(len(data), count, 36, 3)[:, :, [0, 5, 30, 35, 14, 15, 20, 21]]
    tips = data[..., 238:286].reshape(len(data), count, 4, 12)
    endpoint = tips[..., :3] - origins[None, :, None] + tips[..., 6:9] * (config['ms'] / 1000.)
    body = data[..., 72:84].reshape(len(data), count, 4, 3)
    velocity = torch.diff(body, dim=0, prepend=body[:1]) / .008
    acceleration = torch.diff(velocity, dim=0, prepend=velocity[:1]) / .008
    packets = torch.cat((body, endpoint, markers), 2)
    estimates, moments = [], []
    moment = torch.zeros_like(observer.offset)
    observer.tick = 376
    for tick in range(len(data) - 1):
        observer.loaded_tick = tick + 1
        measured = observer.sample(packets[tick], acceleration[tick], body[tick], False)
        if not measured:
            continue
        corners = observer.corners
        normal = normalize(torch.linalg.cross(corners[:, 2] - corners[:, 1], corners[:, 3] - corners[:, 0]), dim=-1)
        normal = torch.where(normal[:, 2:] < 0., -normal, normal)
        force = -observer.stiffness * observer.extension - observer.damping * observer.extension_rate
        previous = observer.moment_offset.clone()
        observer.estimate_offset(normal, data[tick + 1, :, 39:48].reshape(count, 3, 3), force, None)
        if not observer.outage:
            proxy = previous + (observer.moment_offset - previous) * (.095 / .008)
            moment.lerp_(proxy.clamp(-.24, .24), .008 / .095)
        if tick >= 623:
            estimates.append(observer.offset.clone())
            moments.append(moment.clone())
    state = data[623:-1]
    difference = state[..., 6:9] - state[..., :3]
    target = difference[..., :2] - difference[..., 2:] * state[..., 12:14] / state[..., 14:15].clamp_min(.5)
    shapes = np.array([case['shape'] for case in config['payload_scenarios']] if split else ['cube'] * count)
    errors = torch.stack((target, torch.stack(moments) - target, torch.stack(estimates) - target))
    for shape in np.unique(shapes):
        mask = shapes == shape
        rms = errors[:, :, mask].square().sum(-1).mean((1, 2)).sqrt() * 1000.
        yield dict(batch=folder.name, ms=config['ms'], shape=shape, count=int(mask.sum()),
                   zero_mm=round(float(rms[0]), 2), moment_mm=round(float(rms[1]), 2),
                   fused_mm=round(float(rms[2]), 2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    arguments = parser.parse_args()
    for episode in arguments.folders:
        for result in compare(episode):
            print(json.dumps(result), flush=True)
