"""Mechanics of the 6x6 free net; SI units, world XYZ."""

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

from .net_attachment import PROFILES


GRID = np.arange(36).reshape(6, 6)
EDGES = np.vstack([np.column_stack((grid[:, :-1].ravel(), grid[:, 1:].ravel()))
                   for grid in (GRID, GRID.T)])
CORNERS = np.array([0, 5, 30, 35])
MASS = np.full(36, .01)
MASS[CORNERS] = .02
REST = np.column_stack((GRID.ravel() % 6 - 2.5, 2.5 - GRID.ravel() // 6, np.zeros(36))) * .25
INCIDENCE = np.eye(36)[EDGES[:, 1]] - np.eye(36)[EDGES[:, 0]]


def tension(extension, speed, stiffness, damping):
    return (stiffness * extension + damping * speed).clamp_min(0.) * (extension > 0.)


def strain(nodes):
    delta = INCIDENCE @ nodes
    lengths = np.linalg.norm(delta, axis=-1)
    return lengths - .25, delta / np.maximum(lengths[..., None], 1e-12)


def internal(nodes, velocity, stiffness, damping, unilateral=True, cap=None):
    extension, direction = strain(nodes)
    speed = ((INCIDENCE @ velocity) * direction).sum(-1)
    magnitude = stiffness * extension + damping * speed
    if unilateral:
        magnitude = np.where(extension > 0., magnitude.clip(min=0.), 0.)
    if cap is not None:
        magnitude = magnitude.clip(-cap, cap)
    return -INCIDENCE.T @ (direction * magnitude[..., None])


def equilibrium(tips, stiffness, payload=0., connector=PROFILES['A']):
    """Static screening only: distribute the test weight over the four inner nodes."""
    weights = MASS.copy()
    weights[[14, 15, 20, 21]] += payload / 4

    def objective(vector):
        nodes = vector.reshape(36, 3)
        extension, direction = strain(nodes)
        stretch = extension.clip(min=0.)
        offset = nodes[CORNERS] - tips
        gradient = INCIDENCE.T @ (stiffness * stretch[:, None] * direction)
        gradient[:, 2] += 9.81 * weights
        gradient[CORNERS] += connector.stiffness * offset
        energy = .5 * stiffness * (stretch @ stretch) + .5 * connector.stiffness * np.sum(offset**2) + 9.81 * weights @ nodes[:, 2]
        return energy, gradient.ravel()

    initial = REST + tips.mean(0)
    initial[:, 2] -= .9 - np.linalg.norm(REST, axis=1)
    result = minimize(objective, initial.ravel(), jac=True, method='L-BFGS-B',
                      options={'ftol': 1e-15, 'gtol': 1e-8, 'maxiter': 2000})
    if not result.success or abs(result.jac).max() > 1e-5:
        raise RuntimeError(f'Static residual {abs(result.jac).max()}')
    nodes = result.x.reshape(36, 3)
    if np.linalg.norm(nodes[CORNERS]-tips,axis=1).max()*connector.stiffness>connector.max_force:
        raise ValueError('Static equilibrium exceeds attachment capacity')
    return nodes


def perimeter_sag(across, along, payload, stiffness=80.):
    corners = REST[CORNERS].copy()
    corners[:, :2] *= [across / 1.25, along / 1.25]
    interior = np.setdiff1d(GRID.ravel(), CORNERS)
    weights = MASS.copy()
    weights[[14, 15, 20, 21]] += payload / 4
    nodes = REST.copy()
    nodes[CORNERS] = corners
    nodes[interior, 2] = np.linalg.norm(REST[interior], axis=1) - .9

    def objective(vector):
        nodes[interior] = vector.reshape(-1, 3)
        extension, direction = strain(nodes)
        stretch = extension.clip(min=0.)
        gradient = INCIDENCE.T @ (stiffness * stretch[:, None] * direction)
        gradient[:, 2] += 9.81 * weights
        energy = .5 * stiffness * (stretch @ stretch) + 9.81 * weights @ nodes[:, 2]
        return energy, gradient[interior].ravel()

    result = minimize(objective, nodes[interior].ravel(), jac=True, method='L-BFGS-B',
                      options={'ftol': 1e-14, 'gtol': 1e-7, 'maxiter': 1500})
    if not result.success or abs(result.jac).max() > 3e-5:
        raise RuntimeError(f'Fixed-corner static residual {abs(result.jac).max()}')
    nodes[interior] = result.x.reshape(-1, 3)
    return -nodes[:, 2].mean()


def interface_modes(nodes, stiffness, count):
    """Mass-normalized fixed-interface modes and twelve corner constraint modes."""
    extension, direction = strain(nodes)
    tangent = np.zeros((108, 108))
    for edge, unit, stretch in zip(INCIDENCE, direction, extension):
        if stretch > 0.:
            axial = np.outer(unit, unit)
            local = stiffness * (axial + stretch / (.25 + stretch) * (np.eye(3) - axial))
            tangent += np.kron(np.outer(edge, edge), local)
    boundary = (3 * CORNERS[:, None] + np.arange(3)).ravel()
    interior = np.setdiff1d(np.arange(108), boundary)
    block = tangent[np.ix_(interior, interior)]
    values, vectors = eigh(block, np.diag(np.repeat(MASS, 3)[interior]))
    if values[0] < 1e-8:
        raise ValueError('Slack mechanism: fixed-interface reduction unavailable')
    basis = np.zeros((108, 12 + count))
    basis[boundary, :12] = np.eye(12)
    basis[interior, :12] = -np.linalg.solve(block, tangent[np.ix_(interior, boundary)])
    basis[interior, 12:] = vectors[:, :count]
    return basis, np.sqrt(values[:count]) / (2 * np.pi)


def enriched_basis(origin, stiffness, snapshots, count):
    boundary = (3 * CORNERS[:, None] + np.arange(3)).ravel()
    constraint, _ = interface_modes(origin, stiffness, 0)
    deformation = (snapshots - origin).reshape(-1, 108).T
    deformation -= constraint @ deformation[boundary]
    interior = np.setdiff1d(np.arange(108), boundary)
    weight = np.sqrt(MASS.repeat(3)[interior, None])
    vectors, _, _ = np.linalg.svd(weight * deformation[interior], full_matrices=False)
    modes = np.zeros((108, count))
    modes[interior] = vectors[:, :count] / weight
    return np.column_stack((constraint, modes))


def rollout(origin, tips, stiffness, damping, seconds, modes=None, payload=0., unilateral=True, connector=PROFILES['A']):
    """Prescribed endpoint bench; optional central ballast is not free payload contact."""
    mass = MASS.copy()
    mass[[14, 15, 20, 21]] += payload / 4
    nodes = origin.copy()
    velocity = np.zeros_like(nodes)
    gravity = mass[:, None] * np.array([0., 0., -9.81])
    if modes is not None:
        basis = modes if isinstance(modes, np.ndarray) else interface_modes(origin, stiffness, modes)[0]
        inertia = basis.T @ (mass.repeat(3)[:, None] * basis)
        project = np.linalg.solve(inertia, basis.T)
    path = []
    reactions = []
    for step, endpoints in enumerate(tips):
        tip_speed = (endpoints - tips[max(step - 1, 0)]) / seconds
        reaction = connector.stiffness * (endpoints - nodes[CORNERS]) + connector.damping * (tip_speed - velocity[CORNERS])
        reaction /= np.maximum(1., np.linalg.norm(reaction, axis=-1, keepdims=True) / connector.max_force)
        path.append(nodes.copy())
        reactions.append(reaction)
        force = internal(nodes, velocity, stiffness, damping, unilateral) + gravity
        force[CORNERS] += reaction
        if modes is None:
            acceleration = force / mass[:, None]
        else:
            acceleration = (basis @ (project @ force.ravel())).reshape(-1, 3)
        velocity += seconds * acceleration
        nodes += seconds * velocity
    return np.stack(path), np.stack(reactions)
