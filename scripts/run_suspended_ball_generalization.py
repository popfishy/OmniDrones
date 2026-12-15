"""Train and compare one suspended-ball controller across frozen initial conditions."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys


SEEDS = (30102, 30103, 30104)
MODELS = ('legacy', 'staged')
BANDS = ('low', 'medium', 'high')


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n')


def run(script, args, destination):
    destination.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).with_name(script)), *map(str, args)]
    save(destination/'launch.json', command)
    print(destination, flush=True)
    with (destination/'runner.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def evaluate(destination, scenarios, model='zero', checkpoint=None, fine=False, bias=0., video=False):
    args = [destination, '--airframe', 'differential', '--scenarios', scenarios]
    if checkpoint:
        args.extend(['--checkpoint', checkpoint])
    if model == 'staged':
        args.extend(['--override', 'high_speed_reward.enabled=true'])
    if fine:
        args.extend(['--override', 'sim.dt=0.008', '--override', 'env.max_episode_length=2480'])
    if bias:
        args.extend(['--override', f'generalization.ball_height_bias_m={bias}',
                     '--override', 'generalization.net_position_noise_m=0.02'])
    if video:
        args.extend(['--video', '--playback-speed', '1'])
    summary = destination/'summary.json'
    if not summary.is_file():
        run('eval_net_suspended_ball.py', args, destination)
    if not summary.is_file():
        raise RuntimeError(f'Isaac Sim did not write {summary}. See {destination / "runner.log"}.')
    return results(destination/'episodes.csv')


def results(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def train(root, manifests, seeds=SEEDS, models=MODELS):
    for seed in seeds:
        for model in models:
            prior = None
            for phase, frames in (('half', 500000), ('full', 2000000)):
                destination = root/'training'/model/str(seed)/phase
                args = [manifests/'training-profile.json', phase, destination, '--seed', seed,
                        '--frames', frames, '--save-interval', 122]
                if model == 'staged':
                    args.append('--staged')
                if prior:
                    args.extend(['--resume', prior])
                result = destination/'checkpoint.json'
                if not result.is_file():
                    run('train_suspended_ball_speed.py', args, destination)
                prior = destination/load(result)['final']


def select(root, manifests):
    for model in MODELS:
        scores = []
        for seed in SEEDS:
            training = root/'training'/model/str(seed)/'full'
            final = training/load(training/'checkpoint.json')['final']
            last_frame = json.loads((training/'training.jsonl').read_text().splitlines()[-1])['env_frames']
            candidates = sorted(final.parent.glob('checkpoint_*.pt'))
            for checkpoint in candidates:
                if checkpoint == final:
                    continue  # The terminal numbered checkpoint is written at the same boundary or evaluated below.
                evaluate_checkpoint(scores, root, manifests, model, seed, checkpoint)
            if not any(score['seed'] == seed and score['frames'] == last_frame for score in scores):
                evaluate_checkpoint(scores, root, manifests, model, seed, final, frames=last_frame)
        scores.sort(key=lambda row: (-row['complete'], row['tether_exceeded'], row['frames'], row['seed']))
        checkpoint = root/'frozen'/f'{model}.pt'
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root/scores[0]['checkpoint'], checkpoint)
        save(root/'selection'/model/'selection.json', {'chosen': scores[0], 'candidates': scores,
                                                       'frozen': str(checkpoint.relative_to(root))})


def evaluate_checkpoint(scores, root, manifests, model, seed, checkpoint, frames=None):
    rows = evaluate(root/'selection'/model/str(seed)/checkpoint.stem, manifests/'development.json', model, checkpoint)
    scores.append(dict(seed=seed, frames=frames if frames is not None else int(checkpoint.stem.rsplit('_', 1)[-1]),
                       checkpoint=str(checkpoint.relative_to(root)), complete=sum(float(r['complete_success']) for r in rows),
                       tether_exceeded=sum(float(r['peak_attachment_m']) > .12 for r in rows)))


def frozen_policy(root, model):
    return root/load(root/'selection'/model/'selection.json')['frozen'] if model != 'zero' else None


def holdout(root, manifests):
    cases = load(manifests/'holdout.json')
    band_by_seed = {str(case['seed']): case['height_band'] for case in cases}
    comparisons = {}
    for label, fine, bias in (('nominal', False, 0.), ('fine', True, 0.),
                              ('noise-positive', False, .05), ('noise-negative', False, -.05)):
        comparisons[label] = {}
        for model in ('zero', *MODELS):
            comparisons[label][model] = {}
            directory = root/'holdout'/label/model
            all_rows = evaluate(directory, manifests/'holdout.json', model, frozen_policy(root, model), fine, bias)
            for band in BANDS:
                rows = [row for row in all_rows if band_by_seed[row['seed']] == band]
                band_directory = directory/band
                band_directory.mkdir(exist_ok=True)
                with (band_directory/'episodes.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                generated = sum(int(r['reference_generated']) for r in rows)
                complete = sum(int(float(r['complete_success'])) for r in rows)
                comparisons[label][model][band] = dict(episodes=len(rows), generated=generated, complete=complete,
                    planned_flight_rate=complete/generated if generated else None, end_to_end_rate=complete/len(rows),
                    first_failures=dict(Counter(r['first_failure'] for r in rows if r['first_failure'])))
            stages = list(comparisons[label][model].values())
            totals = {key: sum(row[key] for row in stages) for key in ('episodes', 'generated', 'complete')}
            totals['passes_target'] = totals['complete'] >= 54 and all(row['complete'] >= 17 for row in stages)
            comparisons[label][model]['total'] = totals
    save(root/'comparison.json', comparisons)


def replay(root, manifests):
    cases = {str(row['seed']): row for row in load(manifests/'holdout.json')}
    for band in BANDS:
        rows = results(root/'holdout'/'nominal'/'staged'/band/'episodes.csv')
        for result in ('pass', 'fail'):
            eligible = [row for row in rows if bool(float(row['complete_success'])) == (result == 'pass')]
            if not eligible:
                continue
            # Use an extreme initial displacement from among the available cases.
            chosen = max(eligible, key=lambda row: abs(float(row['start_y_m'])) + abs(float(row['start_z_offset_m'])))
            path = root/'cases'/f'{band}-{result}.json'
            save(path, [cases[chosen['seed']]])
            evaluate(root/'video'/f'{band}-{result}', path, 'staged', frozen_policy(root, 'staged'), video=True)
    nominal_failures = [path for path in (root/'video').glob('*-fail/episodes.csv')
                        if not float(results(path)[0]['complete_success'])]
    if not nominal_failures:
        for label, fine in (('fine', True), ('noise-positive', False), ('noise-negative', False)):
            for band in BANDS:
                rows = results(root/'holdout'/label/'staged'/band/'episodes.csv')
                candidate = next((row for row in rows if not float(row['complete_success'])), None)
                if candidate:
                    path = root/'cases'/f'{label}-fail.json'
                    save(path, [cases[candidate['seed']]])
                    bias = .05 if label == 'noise-positive' else -.05 if label == 'noise-negative' else 0.
                    replayed = evaluate(root/'video'/f'{label}-{band}-fail', path, 'staged',
                                        frozen_policy(root, 'staged'), fine, bias, True)
                    if not float(replayed[0]['complete_success']):
                        return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifests', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('stage', choices=('all', 'train', 'select', 'holdout', 'replay', 'report'))
    parser.add_argument('--train-model', choices=MODELS)
    parser.add_argument('--train-seed', type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.train_model or args.train_seed is not None:
        if args.stage != 'train':
            parser.error('Training filters require the train stage')
        train(args.output.resolve(), args.manifests.resolve(),
              (args.train_seed,) if args.train_seed is not None else SEEDS,
              (args.train_model,) if args.train_model else MODELS)
        return
    stages = {'train': train, 'select': select, 'holdout': holdout, 'replay': replay, 'report': report}
    for stage in stages if args.stage == 'all' else (args.stage,):
        stages[stage](args.output.resolve(), args.manifests.resolve())


def report(root, manifests):
    from report_suspended_ball_boundary import plot_events
    from verify_net_speed_video import check
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for axis, model in zip(axes, MODELS):
        for seed in SEEDS:
            rows = []
            for phase in ('half', 'full'):
                log = root/'training'/model/str(seed)/phase/'training.jsonl'
                if log.is_file():
                    rows.extend(json.loads(line) for line in log.read_text().splitlines())
            curve = [(row['env_frames'], row['train/stats.complete_success']) for row in rows
                     if 'train/stats.complete_success' in row]
            if curve:
                axis.plot(*zip(*curve), label=str(seed))
        axis.set(xlabel='Environment frames', ylabel='Training complete pass fraction', title=model, ylim=(0, 1.05))
        if axis.lines:
            axis.legend()
        axis.grid(alpha=.2)
    fig.savefig(root/'training.png', dpi=150)
    plt.close(fig)
    verified = []
    for path in sorted((root/'video').glob('*/summary.json')):
        plot_events(path.parent)
        verified.append(check(path.parent))
    if verified:
        save(root/'video-verification.json', verified)

    comparisons = root/'comparison.json'
    if comparisons.is_file():
        lines = ['# 留出评估结果', '', '每种条件使用相同的 60 个留出组合。', '',
                 '| 步长或状态条件 | 控制组 | 低球 | 中球 | 高球 | 参考生成 | 端到端通过 |',
                 '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
        for condition, groups in load(comparisons).items():
            for model, group in groups.items():
                cells = [f"{group[band]['complete']}/{group[band]['episodes']}" for band in BANDS]
                total = group['total']
                lines.append(f"| {condition} | {model} | {' | '.join(cells)} | "
                             f"{total['generated']}/{total['episodes']} | {total['complete']}/{total['episodes']} |")
        lines.extend(('', '[各档飞行通过率与首个失败原因](comparison.json) · [冻结策略与选模](selection/)', ''))
        if verified:
            lines.append('## 代表回放')
            lines.append('')
            for path in sorted((root/'video').glob('*/summary.json')):
                row = results(path.parent/'episodes.csv')[0]
                outcome = '通过' if float(row['complete_success']) else row['first_failure']
                folder = path.parent.relative_to(root)
                lines.append(f"- 球高 {float(row['ball_height_m']):.2f} m，种子 {row['seed']}，{outcome}。 "
                             f'[回放]({folder}/episode.mp4) · [事件曲线]({folder}/events.png)')
            lines.extend(('', '[视频帧与解码核验](video-verification.json)', ''))
        (root/'results.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
