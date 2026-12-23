"""Audit contact work and load transfer from pre-integration Isaac Sim probes."""

import argparse
from pathlib import Path

import numpy as np

from research.capture.cube.audit import episodes
from research.capture.cube.study import digest, read, write


def dot_rows(first, second):
    return np.sum(first * second, axis=1)


def inspect(folder, row, dt):
    raw = np.load(folder / f'physics-{row["slot"]:03}.npy').astype(np.float64)
    velocity, omega = raw[:, 12:15], raw[:, 15:18]
    node_velocity = raw[:, 126:234]
    force, torque, reaction = raw[:, 234:237], raw[:, 237:240], raw[:, 240:348]
    mass = .2
    inertia = mass * .4**2 / 6
    cube_power = dot_rows(force, velocity) + dot_rows(torque, omega)
    net_power = dot_rows(reaction, node_velocity)
    work = np.cumsum((cube_power + net_power) * dt)
    applied = force[:-1] + raw[:-1, 349:352] - np.array([0., 0., mass * 9.81])
    midpoint_work = dt * (dot_rows(applied, (velocity[1:] + velocity[:-1]) / 2) +
                          dot_rows(torque[:-1], (omega[1:] + omega[:-1]) / 2))
    kinetic = .5 * (mass * dot_rows(velocity, velocity) + inertia * dot_rows(omega, omega))
    residual = np.cumsum(np.diff(kinetic) - midpoint_work)
    active = raw[:, 376] > .5
    lost = np.flatnonzero(active[:-1] & ~active[1:]) + 1
    corner = np.linalg.norm(raw[:, 352:364].reshape(-1, 4, 3), axis=-1)
    tip = np.linalg.norm(raw[:, 364:376].reshape(-1, 4, 3), axis=-1)
    events = np.flatnonzero(np.linalg.norm(force, axis=1) >= .04)
    start = events[0] if events.size else 0
    if events.size:
        speed = np.linalg.norm(node_velocity[start].reshape(36, 3).mean(0))
        assert abs(speed - row['contact_speed_m_s']) < 1e-5
    first_loss = (int(lost[0]) + 1) * dt if lost.size else None
    return dict(slot=row['slot'], scene=row['scene'], route=row['route'], method=row['method'],
                first_contact_s=row['first_contact_s'], first_loss_s=first_loss,
                contact_to_first_loss_s=first_loss - row['first_contact_s'] if lost.size else None,
                corner_saturated_s=((corner[start:] >= 1.9999).sum(0) * dt).tolist(),
                peak_tip_m=tip[start:].max(0).tolist(), cube_work_j=float(cube_power.sum() * dt),
                net_work_j=float(net_power.sum() * dt), pair_work_j=float(work[-1]),
                peak_cumulative_pair_work_j=float(work.max()), peak_cube_balance_error_j=float(abs(residual).max()))


def audit(root, prefix):
    result = []
    for ms in (2, 1):
        folder = root / f'{prefix}-{ms}ms'
        assert read(folder / 'physics-fields.json')['dt'] == ms / 1000
        result.extend(dict(ms=ms, **inspect(folder, row, ms / 1000)) for row in episodes(folder))
    maxima = {key: max(row[key] for row in result) for key in ('peak_cumulative_pair_work_j', 'peak_cube_balance_error_j')}
    passed = maxima['peak_cumulative_pair_work_j'] <= 1e-4 and maxima['peak_cube_balance_error_j'] <= 1e-3
    write(root / f'{prefix}-work.json', dict(maxima=maxima, checks_passed=passed, rows=result,
          source_sha256=digest(Path(__file__)), pair_work_limit_j=1e-4, balance_limit_j=.001))
    print('CONTACT WORK', passed, maxima)
    if not passed:
        raise RuntimeError('Inspect contact energy before proceeding')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--prefix', default='physics')
    args = parser.parse_args()
    audit(args.root, args.prefix)
