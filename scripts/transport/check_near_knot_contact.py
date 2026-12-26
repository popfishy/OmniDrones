"""Reproduce near-knot shared-node contact force jumps without launching Isaac Sim."""
from pathlib import Path
import sys

import torch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'omni_drones/envs/transport'))
from cube_grid_contact import closest_segment_box, cube_grid_contact


def contact_force(nodes, velocity, edges, rotation, spin):
    zero = nodes.new_zeros(1, 3)
    force, torque, reaction, depth, upward = cube_grid_contact(
        zero, rotation[None], zero, spin[None], nodes[None], velocity[None], edges,
        .2, .012, 110., 2.2, .55, 6., shared_nodes=True)
    torch.testing.assert_close(force, -reaction.sum(1))
    torch.testing.assert_close(torque, -torch.linalg.cross(nodes[None], reaction).sum(1))
    first, second = nodes[edges].unbind(1)
    fraction, _, _ = closest_segment_box(first @ rotation, second @ rotation, .2)
    points = first.lerp(second, fraction[:, None])
    return force[0], points, depth.item(), upward.item()


axis = torch.tensor([0., 1., 1.], dtype=torch.float64) / 2**.5
tangent = axis * torch.tensor([1., 1., -1.])
knot = torch.tensor([0., .2, .2], dtype=axis.dtype) + .011 * axis
edges = torch.tensor([[0, 1], [0, 2], [0, 3]])
print('shift mm / max contact separation mm / depth mm / normal force N')
for shift in (0., .0001, .0005, .001, .002):
    ends = torch.stack([
        knot,
        knot + .25 * tangent - shift * axis,
        knot - .25 * tangent - shift * axis,
        knot + .25 * axis,
    ])
    force, points, depth, _ = contact_force(
        ends, (-.73 * axis).expand_as(ends), edges,
        torch.eye(3, dtype=axis.dtype), torch.zeros_like(axis))
    print([round(shift * 1000, 4), round(torch.pdist(points).max().item() * 1000, 6),
           round(depth * 1000, 6), round(-force.dot(axis).item(), 6)])
