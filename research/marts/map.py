"""Offline safety queries against the authors' S-turn scan, in metres."""

import heapq
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from research.marts.build import CACHE
from research.marts.planner import AZIMUTH, LENGTH


def scan():
    with (CACHE / 'ros/path_searcher/pcd/map_init_4.pcd').open('rb') as stream:
        header = [stream.readline().decode().strip() for _ in range(11)]
        if header[-1] != 'DATA binary' or header[9] != 'POINTS 302349' or not header[2].endswith(' x y z _'):
            raise ValueError('Unexpected S-turn scan layout')
        points = np.fromfile(stream, '<f4', 302349 * 20).reshape(-1, 20)[:, 16:19]
    return cKDTree(points)


def margins(tree, load, drones):
    def nearest(samples):
        return tree.query(samples, distance_upper_bound=2.)[0].clip(max=2.)

    drone = nearest(drones).min(axis=-1) - .3
    payload = nearest(load) - .2
    fractions = np.arange(1, 12) / 12
    samples = load[:, None, None, :] + (drones - load[:, None])[:, :, None] * fractions[:, None]
    cable = nearest(samples).min(axis=(1, 2)) - .2
    return np.column_stack((payload, drone, cable))


def astar(tree, height=.8, resolution=.2, margin=.12):
    start = np.array([-6.43, -2.28, height])
    goal = np.array([6.5, 2.75, height])
    grid = np.mgrid[-7:7:resolution, -3:4:resolution].transpose(1, 2, 0)
    centers = np.column_stack((grid.reshape(-1, 2), np.full(grid.size // 2, height)))
    angle = 2 * np.pi / 9
    offsets = LENGTH * np.column_stack((np.sin(angle) * np.cos(AZIMUTH), np.sin(angle) * np.sin(AZIMUTH),
                                        np.full(3, np.cos(angle))))
    clearance = margins(tree, centers, centers[:, None] + offsets).min(1).reshape(grid.shape[:2])
    def nearest(point):
        return tuple(np.unravel_index(np.linalg.norm(grid - point[:2], axis=2).argmin(), clearance.shape))

    first, last = nearest(start), nearest(goal)
    queue = [(0., first)]
    costs = {first: 0.}
    parent = {}
    while queue:
        _, here = heapq.heappop(queue)
        if here == last:
            break
        for horizontal, vertical in product((-1, 0, 1), repeat=2):
            neighbor = (here[0] + horizontal, here[1] + vertical)
            if not (0 <= neighbor[0] < grid.shape[0] and 0 <= neighbor[1] < grid.shape[1]):
                continue
            available = clearance[neighbor]
            if available < margin:
                continue
            cost = costs[here] + np.hypot(horizontal, vertical) * (1 + .2 / available)
            if cost < costs.get(neighbor, np.inf):
                costs[neighbor] = cost
                parent[neighbor] = here
                heuristic = np.linalg.norm(grid[neighbor] - grid[last]) / resolution
                heapq.heappush(queue, (cost + heuristic, neighbor))
    if last not in parent:
        raise ValueError('No safe S-turn route on this formation slice')
    route = [goal]
    while last != first:
        last = parent[last]
        route.append(np.r_[grid[last], height])
    route[-1] = start
    return np.array(route[::-1])
