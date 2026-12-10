"""Select a suspended-ball checkpoint by deterministic development outcomes."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('case')
    parser.add_argument('training', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--staged', action='store_true')
    parser.add_argument('--seed', type=int, default=103100)
    parser.add_argument('--batch', type=int, default=6)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    candidates = sorted(args.training.resolve().glob('wandb/offline-run-*/files/checkpoint_*.pt'))
    candidates = [p for p in candidates if p.stem != 'checkpoint_final']
    if not candidates:
        raise RuntimeError('No numbered training checkpoints found')
    scores = []
    runner = Path(__file__).with_name('run_suspended_ball_boundary.py')
    for p in candidates:
        folder = output/p.stem
        command = [sys.executable, str(runner), str(args.manifest), str(folder), '--case', args.case,
                   '--checkpoint', str(p), '--batch', str(args.batch), '--seed', str(args.seed)]
        if args.staged:
            command.append('--staged-reward')
        subprocess.run(command, check=True)
        episodes = folder/args.case/'episodes.csv'
        with episodes.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        scores.append(dict(checkpoint=os.path.relpath(p, output), frames=int(p.stem.split('_')[-1]),
                           high_speed_complete=sum(float(row['high_speed_complete']) for row in rows),
                           complete=sum(float(row['complete_success']) for row in rows),
                           speed_pass=sum(float(row['speed_pass']) for row in rows),
                           on_target=sum(4.55 <= float(row['contact_speed_m_s'] or 0) <= 4.60 and
                                         float(row['high_speed_complete']) for row in rows)))
    best = max(scores, key=lambda x: (x['high_speed_complete'], x['complete'], x['on_target'], -x['frames']))
    (output/'selection.json').write_text(json.dumps(dict(chosen=best, candidates=scores), indent=2)+'\n')


if __name__ == '__main__':
    main()
