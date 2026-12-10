"""Plot matched MAPPO training and prepare replay selections from the holdout."""

import argparse
import json
from pathlib import Path

from report_suspended_ball_boundary import read, summarize
import matplotlib.pyplot as plt


def select_replays(root):
    cases = {}
    for model in ('legacy', 'staged'):
        rows = read(root/'holdout'/model/'vx435_long'/'episodes.csv')
        cases[model] = [(float(row['contact_speed_m_s'] or 0), int(row['seed']), row) for row in rows]
    selections = []
    for model in ('staged', 'legacy'):
        passing = [row for row in cases[model] if float(row[2]['high_speed_complete'])]
        if passing:
            speed, seed, _ = max(passing, key=lambda row: row[0])
            selections.append(dict(label=f'{model}-pass', model=model, seed=seed, holdout_m_s=speed))
    failing = [(speed, seed, row) for speed, seed, row in cases['staged']
               if speed > 4.5 and not float(row['complete_success'])]
    if failing:
        speed, seed, row = max(failing, key=lambda entry: entry[0])
        selections.append(dict(label='staged-fail', model='staged', seed=seed, holdout_m_s=speed,
                               first_failure=row['first_failure']))
    (root/'replays.json').write_text(json.dumps(selections, indent=2)+'\n')


def plot_training(root):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for model, label in (('legacy', 'Legacy reward'), ('staged', 'Staged reward')):
        path = root/'training'/model/'training.jsonl'
        train = [json.loads(line) for line in path.read_text().splitlines()]
        for ax, key, ylabel in (
            (axes[0, 0], 'policy_loss', 'Policy loss'),
            (axes[0, 1], 'value_loss', 'Value loss'),
            (axes[1, 0], 'train/stats.high_speed_complete', 'Exploratory high-speed pass fraction'),
            (axes[1, 1], 'train/stats.contact_speed_m_s', 'Mean contact speed (m/s)'),
        ):
            selected = [row for row in train if key in row]
            ax.plot([r['env_frames'] for r in selected], [r[key] for r in selected], 'o-',
                    markersize=3, label=label)
            ax.set(xlabel='Environment frames', ylabel=ylabel)
            ax.grid(alpha=.2)
    axes[0, 0].legend()
    fig.savefig(root/'training.png', dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    select_replays(args.root)
    plot_training(args.root)
    summarize(args.root)


if __name__ == '__main__':
    main()
