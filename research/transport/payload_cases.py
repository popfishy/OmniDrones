"""Indexed, reproducible payload draws shared by all transport observers."""

import numpy as np


SHAPES = ('cube', 'box', 'sphere')
RANGES = ((.10, .15), (.15, .25), (.25, .30))
SPLITS = {'check': (7700000, 9), 'develop': (7710000, 18), 'test': (7720000, 90), 'retest': (7730000, 90)}


def payload_case(split, identifier):
    base, count = SPLITS[split]
    if not base <= identifier < base + count:
        raise ValueError('Scene outside requested split')
    return draw_payload(identifier,identifier-base,split=='check')


def draw_payload(identifier, index, check=False):
    repeat, group = divmod(index, 9)
    shape = SHAPES[group//3]
    low, high = RANGES[group%3]
    random = np.random.default_rng(identifier+2100000)
    mass = random.uniform(low, high)
    width = random.uniform(.35, .45)
    if repeat == 0:
        mass = (.10, .20, .30)[group%3]
        width = (.45, .40, .35)[group%3]
    dimensions = np.full(3, width)
    if shape == 'box':
        while np.ptp(dimensions) < .05:
            dimensions = random.uniform(.35, .45, 3)
        if repeat == 0:
            dimensions = random.permutation([.35, width, .45])
    rpy = np.zeros(3)
    if shape != 'sphere':
        rpy[:2] = random.uniform(-np.pi/12, np.pi/12, 2)
        rpy[2] = random.uniform(-np.pi, np.pi)
    angle = random.uniform(-np.pi, np.pi)
    offset = .03*np.sqrt(random.random())*np.array([np.cos(angle), np.sin(angle)])
    if check:
        if group%3 == 0:
            rpy[:] = 0.
            offset[:] = 0.
        elif group%3 == 1:
            rpy[:] = 0.
            offset[:] = [.03, 0.]
        elif shape != 'sphere':
            rpy[:2] = [np.pi/12, -np.pi/12]
    return dict(id=identifier, group=group, shape=shape, dimensions=dimensions.tolist(),
                mass_kg=mass, rpy=rpy.tolist(), offset=offset.tolist(), paired=repeat<2)


def payload_batch(split, base, count):
    return [payload_case(split, identifier) for identifier in range(base, base+count)]


def physical_config(config, slot):
    if not config.get('payload_scenarios'):
        return config
    case = config['payload_scenarios'][slot]
    return dict(config, payload_mass=case['mass_kg'], shape=case['shape'], dimensions=case['dimensions'])
