"""Offline corner-driven MSD checks. Ballast is not a free-contact flight."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from omni_drones.planning.net_dynamics import CORNERS, REST, enriched_basis, equilibrium, interface_modes, rollout, strain
from research.common.runtime import save_csv


def drive(tips, period, axis, amplitude):
    time = np.arange(0., 4. + period / 2, period)
    phase = np.clip((time - .5) / 2., 0., 1.)
    pulse = np.sin(np.pi * phase)**4 * amplitude
    shift = np.zeros((len(time), 4, 3))
    if axis < 3:
        shift[:, :, axis] = pulse[:, None]
    elif axis == 3:
        shift[:, :, 0] = pulse[:, None]
        shift[:, :, 1] = (pulse * np.cos(np.pi * phase))[:, None]
    else:
        shift[:, :, 2] = .1 * pulse[:, None] * np.array([1., 0., 0., -1.])
    return tips + shift


def rms(vector):
    return np.sqrt((vector**2).sum(-1).mean())


def compare(reference, estimate):
    nodes, forces = reference
    reduced, predicted = estimate
    normalized = (np.linalg.norm(predicted, axis=-1) - np.linalg.norm(forces, axis=-1)) / np.linalg.norm(forces[0], axis=-1)
    return dict(net_rmse=rms(reduced.mean(1) - nodes.mean(1)),
                tension_rmse=np.sqrt((normalized**2).mean()),
                peak_error=np.max(abs(np.linalg.norm(predicted, axis=-1).max(0) - np.linalg.norm(forces, axis=-1).max(0))))


def calibration(old):
    rows = []
    for mode, prefix, ballast in [('empty', '151153', 0.), ('loaded', '151838', .2)]:
        folder, = (old / 'episodes').glob(f'{mode}-hover-{prefix}-*')
        data = np.load(folder / 'trace.npz')['data'][-125:]
        tips = (data[:, :, 60:72] - data[:, :, 204:216]).reshape(-1, 4, 3).mean(0)
        for stiffness in (4., 16., 24., 40., 60., 80., 120.):
            equilibrium_nodes = equilibrium(tips, stiffness, ballast)
            rows.append(dict(slot=len(rows), mode=mode, stiffness=stiffness, measured_sag=data[:, :, 18:22].mean(),
                             predicted_sag=equilibrium_nodes[CORNERS, 2].mean() - equilibrium_nodes[:, 2].mean(),
                             mean_height_error=equilibrium_nodes[:, 2].mean(),
                             peak_stretch=strain(equilibrium_nodes)[0].max()))
    return rows


def bench(output, stiffness, damping):
    rows = []
    for ballast in (0., .2):
        tips = REST[CORNERS] * .65
        initial = equilibrium(tips, stiffness, ballast)
        print('ballast', ballast, 'frequencies', interface_modes(initial, stiffness, 12)[1], flush=True)
        snapshots = []
        for axis in range(5):
            for amplitude in (-.25, -.075, .075, .25):
                boundary = drive(tips, .002, axis, amplitude)
                nodes, _ = rollout(initial, boundary, stiffness, damping, .002, payload=ballast)
                safe = np.linalg.norm(nodes[:, CORNERS] - boundary, axis=-1).max(1) < .12
                snapshots.extend(nodes[np.logical_and.accumulate(safe)][::10])
        basis = enriched_basis(initial, stiffness, np.stack(snapshots), 36)
        np.savez(output / f'interface-{ballast}.npz', basis=basis, origin=initial, stiffness=stiffness, damping=damping)
        for axis in range(5):
            for amplitude in (.1, .35, .5):
                boundary = drive(tips, .002, axis, amplitude)
                reference = rollout(initial, boundary, stiffness, damping, .002, payload=ballast)
                nodes, forces = reference
                metrics = dict(ballast=ballast, axis=axis, amplitude=amplitude,
                               peak_acc=np.linalg.norm(np.gradient(np.gradient(boundary, .002, axis=0), .002, axis=0), axis=-1).max(),
                               tip=np.linalg.norm(nodes[:, CORNERS] - boundary, axis=-1).max(),
                               cap_steps=int((np.linalg.norm(forces, axis=-1) >= 1.999).any(1).sum()))
                for count in (4, 8, 12):
                    estimate = rollout(initial, boundary, stiffness, damping, .002, count, ballast)
                    rows.append(dict(metrics, variant=f'ROM{count}', **compare(reference, estimate)))
                for count in (4, 8, 12, 24, 36):
                    estimate = rollout(initial, boundary, stiffness, damping, .002, basis[:, :12+count], ballast)
                    rows.append(dict(metrics, variant=f'multi{count}', **compare(reference, estimate)))
                fine = rollout(initial, drive(tips, .001, axis, amplitude), stiffness, damping, .001, payload=ballast)
                rows.append(dict(metrics, variant='1ms', **compare(reference, [item[::2] for item in fine])))
                bilateral = rollout(initial, boundary, stiffness, damping, .002, payload=ballast, unilateral=False)
                rows.append(dict(metrics, variant='bilateral', **compare(reference, bilateral)))
                for degrees in (90, 180, 270):
                    rotation = Rotation.from_euler('z', degrees, degrees=True).as_matrix().round()
                    mapping = np.linalg.norm(REST[:, None] @ rotation - REST[None], axis=-1).argmin(1)
                    permutation = np.array([np.flatnonzero(CORNERS == node)[0] for node in mapping[CORNERS]])
                    transformed = (boundary @ rotation)[:, np.argsort(permutation)]
                    moved, loads = rollout(initial, transformed, stiffness, damping, .002, payload=ballast)
                    estimate = (moved[:, mapping] @ rotation.T, loads[:, permutation] @ rotation.T)
                    rows.append(dict(metrics, variant=f'rotate{degrees}', **compare(reference, estimate)))
    save_csv(output / 'bench.csv', [dict(slot=index, **row) for index, row in enumerate(rows)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--stiffness', type=float, default=80.)
    parser.add_argument('--damping', type=float, default=.2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / 'calibration.csv', calibration(args.old))
    bench(args.output, args.stiffness, args.damping)
