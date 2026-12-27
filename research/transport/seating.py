"""Screen the common vertical seating motion against measured and planned endpoint dynamics."""

import argparse
from pathlib import Path

import numpy as np

from research.common.runtime import read, save_csv
from research.transport.payload_cases import physical_config
from research.transport.prediction import attachment_peak, contact_state, inputs, library, predict, projection


def cushion_height(seconds):
    def pulse(start, duration, acceleration):
        phase = np.clip((seconds - start) / duration, 0., 1.)
        position = duration**2 * (phase**2 / 4. + (np.cos(2. * np.pi * phase) - 1.) / (8. * np.pi**2))
        return acceleration * (position + .5 * duration * np.maximum(seconds - start - duration, 0.))

    phase = np.clip((seconds - 1.295) / 1.8, 0., 1.)
    rise = .3276 * phase**3 * (10. - 15. * phase + 6. * phase**2)
    height = pulse(.055, .42, -2.6) + pulse(.475, .78, 1.4) + rise
    return np.where(phase == 1., 0., height)


def screen(root, folder):
    config = read(folder / 'config.json')
    if config['payload_split'] != 'check' or config['route'] != 'hover' or config.get('soft_seat'):
        raise ValueError('Use only the original seating calibration hovers')
    ms = config['ms']
    steps = 8 // ms
    matrices = projection(np.empty((108, 0)))
    contact = contact_state(folder, config)
    with np.load(folder / 'trace.npz') as data:
        trace = data['data'][:625].astype(float)
        origins = data['origins']
    for driven in (True, False):
        function = library(root / 'diagnostics', not driven, 'smooth')
        for slot, case in enumerate(config['payload_scenarios']):
            physical = physical_config(config, slot)
            state = trace[:, slot]
            initial, command = inputs(state, origins[slot], contact[:len(trace), slot], ms, steps, driven)
            actual = attachment_peak(state).max()
            clock = np.arange(len(command) * steps) * ms / 1000. + .008
            for variant in ('baseline', 'soft'):
                change = command.copy().reshape(-1, 3, 4, 3)
                if variant == 'soft':
                    height = cushion_height(clock - (.022 if driven else 0.))
                    rate = np.gradient(height, ms / 1000.)
                    delta = np.stack([height, rate, np.gradient(rate, ms / 1000.)], 1)
                    change[:, :, :, 2] += delta[:, :, None]
                result = predict(function, initial[0], change.reshape(command.shape), physical, driven, matrices)
                peaks = result[:, 13:17].max(1)
                yield dict(slot=slot, scene=case['id'], shape=case['shape'], mass_kg=case['mass_kg'], ms=ms,
                           model='measured-tip' if driven else 'indi-command', variant=variant,
                           actual_baseline_mm=actual * 1000., peak_mm=peaks.max() * 1000.,
                           peak_s=(peaks.argmax() + 2) * .008, demand_n=result[:, 18].max(),
                           depth_mm=result[:, 17].max() * 1000., ready_min_n=result[-125:, 19].min(),
                           ready_supported=int(result[-125:, 20].all()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('hovers', type=Path, nargs='+')
    args = parser.parse_args()
    rows = [row for folder in args.hovers for row in screen(args.root, folder)]
    save_csv(args.root / 'diagnostics' / 'seating.csv', rows)
    for name in ('baseline', 'soft'):
        selected = [row for row in rows if row['variant'] == name]
        print(name, 'peak mm', max(row['peak_mm'] for row in selected), 'depth mm',
              max(row['depth_mm'] for row in selected), 'ready', sum(row['ready_supported'] for row in selected),
              '/', len(selected))
