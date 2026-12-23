"""Independent scene assignments for one-episode PhysX batches."""

import numpy as np


SHAPES = ('cube', 'box', 'sphere')
SEED = 13201


def sample(scene, stage, index):
    random = np.random.default_rng(scene)
    start = np.zeros(3)
    heights = np.zeros(4)
    target = np.array([0., 0., 3.2])
    mass = .2
    shape = 'cube'
    dimensions = np.full(3, .4)
    angles = np.zeros(3)
    if stage in (0, -1):
        start[:2] = random.uniform(-1., 1., 2) * [.06, .08]
        if index % 2:
            target += random.uniform(-1., 1., 3) * [.05, .05, .04]
    if stage in (1, 5):
        start = random.uniform(-1., 1., 3) * [.25, .25, .10]
        heights = random.normal(size=4)
        heights = (heights - heights.mean()) * random.uniform(0., .10) / np.ptp(heights)
        if stage == 1 and index < 4:
            heights = np.roll([-.055, -.005, .045, .015], index)
    if stage in (2, 5):
        target += random.uniform(-.15, .15, 3)
    if stage in (3, 5) and not (stage == 3 and index == 0):
        mass = random.uniform(.15, .25)
        dimensions[:] = random.uniform(.35, .45)
    if stage in (4, 5):
        shape = SHAPES[index % 3]
        dimensions[:] = random.uniform(.35, .45)
        if shape == 'box':
            while np.ptp(dimensions) < .05:
                dimensions = random.uniform(.35, .45, 3)
        if shape != 'sphere':
            angles = random.uniform(-1., 1., 3) * [15., 15., 180.]
    return dict(scene=scene, stage=stage, route=0 if stage == -1 else 2, offset=start[:2].tolist(),
                dz=start[2], heights=heights.tolist(), target=target.tolist(), mass=mass, shape=shape,
                dimensions=dimensions.tolist(), rpy=angles.tolist())


def batch(phase, stage=0, iteration=0):
    if phase == 'check':
        groups = [(1, 4), (2, 1), (3, 2), (4, 3), (5, 3), (-1, 1)]
        base = 2220000
    elif phase == 'train':
        groups = [(stage, 96 if stage == 5 else 60), (0, 12 if stage == 5 else 10), (-1, 12 if stage == 5 else 10)]
        if 1 < stage < 5:
            groups.extend((prior, 6) for prior in range(1, stage))
        base = 2300000 + 10000 * stage + 200 * iteration
    elif phase == 'dev':
        groups = [(stage, 30), (0, 6), (-1, 6)]
        base = 2400000 + 10000 * stage
    elif phase == 'test':
        groups = [(1, 24), (2, 24), (3, 24), (4, 24), (5, 60), (0, 20), (-1, 16)]
        base = 2500000
    else:
        raise ValueError(phase)
    assignments = []
    for group, count in groups:
        for index in range(count):
            assignments.append(sample(base + len(assignments), group, index))
    return assignments


def inertia(case):
    squared = np.square(case['dimensions'])
    if case['shape'] == 'sphere':
        return case['mass'] * squared / 10
    return case['mass'] * (squared.sum() - squared) / 12
