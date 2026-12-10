"""Run the maneuver suite with shared flight starts and archived arguments."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
from shutil import copy2
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
PRESETS = ROOT / 'cfg/task/NetGateTrajectoryManeuverLevels.yaml'
TRACKING_LIMITS = {
    1: (0.20, 0.40, 0.22, 0.75),
    2: (0.32, 0.72, 0.59, 1.60),
    3: (0.35, 0.78, 0.63, 1.75),
    4: (0.38, 0.82, 0.74, 1.95),
}


def overrides(kind, preset, path_seed):
    base = 'trajectory.generated'
    wide_x = preset['wide_x']
    finish = wide_x + (3 if preset['level'] < 3 else 4)
    assessment = ['position_rmse_m', 'position_peak_m', 'velocity_rmse_m_s', 'velocity_peak_m_s']
    return [
        f'{base}.kind={kind}', f'{base}.seed={path_seed}', f'{base}.timing={preset["timing"]}',
        f'{base}.speed_m_s={preset["speed"]}', f'{base}.amplitude={preset["amplitude"]}',
        f'{base}.recovery_margin_m={preset.get("recovery_margin", 2.4)}',
        f'gates=[[-9.0,0.0],[{wide_x},0.0]]', f'finish_x={finish}',
        'field_size=[82,36]', 'env.env_spacing=86',
    ] + [f'trajectory.assessment.{key}={value}' for key, value in zip(assessment, TRACKING_LIMITS[preset['level']])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--stage', choices=('development', 'holdout', 'video', 'train'), required=True)
    parser.add_argument('--kind', action='append', default=[])
    parser.add_argument('--payload', choices=('empty', 'loaded'), action='append', default=[])
    parser.add_argument('--method', choices=('zero', 'old', 'new'), action='append', default=[])
    parser.add_argument('--first-seed', type=int)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--batch', type=int, default=20)
    parser.add_argument('--frames-per-level', type=int, default=24576)
    parser.add_argument('--stress', action='store_true', help='run a separate high-bank, faster L4 trial')
    parser.add_argument('--reduced-load-envelope', action='store_true',
                        help='test reduced speed and bank for loaded reversals and figure-eight')
    parser.add_argument('--gentle-eight', action='store_true',
                        help='test the loaded figure-eight at a second reduced envelope')
    args = parser.parse_args()
    args.output = args.output.resolve()
    presets = yaml.safe_load(PRESETS.read_text())
    names = args.kind or list(presets)
    payloads = args.payload or ['empty', 'loaded']
    if set(names) - presets.keys():
        parser.error(f'Unknown maneuver(s): {set(names) - presets.keys()}')
    if args.stress and (args.stage not in {'development', 'video'} or any(presets[k]['level'] != 4 for k in names)):
        parser.error('Stress runs require L4 and development or video')
    if args.reduced_load_envelope and (args.stress or args.stage == 'train' or payloads != ['loaded']
                                       or set(names) - {'figure_eight', 'reversals'}):
        parser.error('Reduced load envelope requires loaded reversals or figure_eight evaluation')
    if args.gentle_eight and (not args.reduced_load_envelope or names != ['figure_eight']):
        parser.error('Gentle eight requires --reduced-load-envelope --kind figure_eight')
    old = ROOT / 'quality_reports/26-12-04-net_gate_trajectory/selection'
    for payload in payloads:
        task = 'NetGateTrajectoryManeuver' + ('Loaded' if payload == 'loaded' else '')
        if args.stage == 'train':
            kinds = args.kind or ['crest', 's_left', 'reversals', 'helix']
            checkpoint = old / payload / 'selected.pt'
            for stage, kind in enumerate(kinds, 1):
                destination = args.output / 'training' / payload / f'{stage}_{kind}'
                destination.mkdir(parents=True, exist_ok=True)
                seed = 309 + stage
                trained = int(subprocess.check_output([
                    sys.executable, '-c', 'import sys,torch; print(torch.load(sys.argv[1],map_location="cpu")["_training_frames"])', str(checkpoint)
                ], text=True).splitlines()[-1])
                batch_frames = 12 * 64
                # A level needs enough samples for at least one complete rollout per worker.
                increment = max(args.frames_per_level, {1: 24576, 2: 24576, 3: 32256, 4: 46080}[presets[kind]['level']])
                frames = ((trained + batch_frames - 1) // batch_frames) * batch_frames + increment
                launch = [sys.executable, 'train.py', f'task={task}', 'algo=mappo_net_gate', 'headless=true',
                          'record_video=false', 'wandb.mode=offline', 'task.env.num_envs=12',
                          f'total_frames={frames}', 'save_interval=16', 'eval_interval=-1', '+eval_at_start=false', '+final_eval=false',
                          f'seed={seed}', f'resume={checkpoint}', f'hydra.run.dir={destination / "hydra"}']
                launch += [f'task.{item}' for item in overrides(kind, presets[kind], 661)]
                if not (destination / 'wandb/latest-run/files/checkpoint_final.pt').is_file():
                    execute(launch, destination, cwd=ROOT / 'scripts', env=dict(os.environ, WANDB_DIR=str(destination)), retries=2,
                            expected=destination / 'wandb/latest-run/files/checkpoint_final.pt')
                run = destination / 'wandb/latest-run'
                checkpoint = (run / 'files/checkpoint_final.pt').resolve(strict=True)
                history = next(run.glob('*.wandb'))
                subprocess.run([sys.executable, 'scripts/report_net_gate_training.py', str(history), str(destination), '--gates', '2'], cwd=ROOT, check=True)
            target = args.output / 'training' / payload / 'checkpoint.pt'
            temporary = target.with_suffix(f'.{os.getpid()}.tmp')
            copy2(checkpoint, temporary)
            temporary.replace(target)
            continue
        for kind in names:
            for method in args.method or ['zero']:
                suffix = ('_stress' if args.stress else '_gentle' if args.gentle_eight
                          else '_reduced' if args.reduced_load_envelope else '')
                name = kind + suffix
                destination = args.output / args.stage / payload / name / method
                destination.mkdir(parents=True, exist_ok=True)
                checkpoint = {'zero': 'zero', 'old': old / payload / 'selected.pt',
                              'new': args.output / 'training' / payload / 'checkpoint.pt'}[method]
                seed = args.first_seed if args.first_seed is not None else (92000 if args.stage == 'development' else 95100)
                samples = args.episodes if args.stage == 'holdout' else 1
                launch = [sys.executable, 'scripts/eval_net_gate.py', str(checkpoint), str(destination), '--task', task,
                          '--episodes', str(samples), '--batch', str(min(samples, args.batch)), '--first-seed', str(seed),
                          '--suite', 'development' if args.stage == 'development' else 'holdout']
                for item in overrides(kind, presets[kind], 183):
                    launch += ['--task-override', item]
                if args.stress:
                    launch += ['--task-override', 'trajectory.generated.bank_deg=40',
                               '--task-override', 'trajectory.generated.speed_m_s=3.55']
                if args.reduced_load_envelope:
                    speed, bank = (2.37, 16) if kind == 'figure_eight' else (2.35, 5)
                    if args.gentle_eight:
                        speed, bank = 2.10, 11.5
                    launch += ['--task-override', f'trajectory.generated.bank_deg={bank}',
                               '--task-override', f'trajectory.generated.speed_m_s={speed}']
                if args.stage == 'video':
                    launch += ['--video-seed', str(seed)]
                if args.stage == 'development':
                    launch += ['--trace']
                marker = destination / (f'video_{seed}.json' if args.stage == 'video' else f'{args.stage}.json')
                if not marker.exists():
                    execute(launch, destination, cwd=ROOT, retries=2, expected=marker)


def execute(launch, destination, retries=0, expected=None, **kwargs):
    (destination / 'command.json').write_text(json.dumps(launch, indent=2) + '\n')
    print(destination, flush=True)
    path = destination / 'run.log'
    for attempt in range(retries + 1):
        with ExitStack() as stack:
            # Two Isaac processes fit on the experiment GPU. A third can fail at scene initialization.
            slots = [stack.enter_context(Path(f'/tmp/omnidrones-maneuvers-{os.getuid()}-{i}.lock').open('a')) for i in range(2)]
            while True:
                for slot in slots:
                    try:
                        fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        continue
                else:
                    time.sleep(2)
                    continue
                break
            with path.open('w') as log:
                result = subprocess.run(launch, stdout=log, stderr=subprocess.STDOUT, **kwargs)
        if result.returncode == 0 and (expected is None or expected.is_file()):
            return
        log_text = path.read_text(errors='replace')
        retryable = any(error in log_text for error in (
            'Failed to create simulation view backend', 'VK_ERROR_DEVICE_LOST',
            'Non-finite initial PhysX state before maneuver rollout',
        ))
        if not retryable or attempt == retries:
            result.check_returncode()
            raise RuntimeError(f'Isaac Sim exited without writing {expected}; see {path}')
        path.rename(destination / f'initialization_retry_{attempt + 1}.log')
        time.sleep(4)


if __name__ == '__main__':
    main()
