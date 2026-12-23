"""Run each one-episode batch in a clean Kit process to resample real shapes."""

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo

from research.common.scenarios import SEED, batch
from research.common.runtime import ROOT, ROUTES, read, write
from research.capture.generalization.run import OUT, ORIGINAL


def log(root, *values):
    message = ' '.join(map(str, [datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'), *values]))
    print(message, flush=True)
    with (root / 'series.log').open('a') as stream:
        print(message, file=stream)


def run(root, phase, stage, iteration, method, ms):
    name = phase + (f'-s{stage}-{iteration}' if stage else '') + f'-{method}-{ms}ms'
    output = root / f'{name}.csv'
    if not output.exists():
        log(root, 'BEGIN', name)
        command = [sys.executable, '-u', '-m', 'research.capture.generalization.run', phase, '--stage', str(stage),
                   '--iteration', str(iteration), '--method', method, '--ms', str(ms), '--output', str(root)]
        with tempfile.TemporaryFile(mode='w+') as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            stream.seek(0)
            text = stream.read()
            if not output.exists() or f'COMPLETE {name} ' not in text:
                raise RuntimeError(text[-2800:])
            for line in text.splitlines():
                if line.startswith(('TRAINED', 'COMPLETE')):
                    log(root, line)
    with output.open() as stream:
        records = list(csv.DictReader(stream))
    assert [int(row['scene']) for row in records] == [case['scene'] for case in batch(phase, stage, iteration)]
    return records


def select(root, iteration, records):
    joint = [row for row in records if row['stage'] == '5']
    key = [sum(int(row['passed']) for row in joint),
           min(sum(int(row['passed']) for row in joint if row['shape'] == shape) for shape in ['cube', 'box', 'sphere']),
           sum(int(row['passed']) for row in records), -sum(float(row['depth_stop_s']) > 0 for row in records)]
    selection = root / 'selection.json'
    if not selection.exists() or key > read(selection)['key']:
        shutil.copyfile(root / 'latest.pt', root / 'best.pt')
        write(selection, dict(iteration=iteration, key=key, criterion='2ms dev: joint passes, weakest shape, total passes, fewest stops'))
        log(root, 'SELECT', iteration, key)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['series', 'test'])
    parser.add_argument('--joint-batches', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    if root == OUT.resolve() or args.joint_batches < 1:
        parser.error('Choose a new output directory and at least one joint batch')
    root.mkdir(parents=True, exist_ok=True)
    os.environ.update(DISPLAY='', OMNI_KIT_ALLOW_TELEMETRY='0', DISABLE_TELEMETRY='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      PYTHONPATH=f"{ROOT}:" + os.environ.get('PYTHONPATH', ''))
    if args.phase == 'series':
        if not (root / 'run.json').exists():
            write(root / 'run.json', dict(source=str(ORIGINAL.relative_to(ROOT)), routes=ROUTES, seed=SEED,
                  control_ms=8, train_ms=2, gamma=.999, gae=.985, actor_lr=.00008, value_scale=25,
                  retain_entry_normal=True, scene_generator='research/common/scenarios.py', joint_batches=args.joint_batches,
                  train_base=2300000, dev_base=2400000, test_base=2500000, depth_limit_m=.045, attachment_limit_m=.12))
        for stage in range(1, 6):
            for iteration in range(args.joint_batches if stage == 5 else 1):
                run(root, 'train', stage, iteration, 'original' if stage == 1 else 'latest', 2)
                dev = run(root, 'dev', stage, iteration, 'latest', 2)
                if stage == 5:
                    select(root, iteration, dev)
        run(root, 'dev', 5, read(root / 'selection.json')['iteration'], 'best', 1)
    else:
        for method in ['original', 'best', 'zero']:
            for ms in [2, 1]:
                run(root, 'test', 0, 0, method, ms)
    log(root, 'DONE', args.phase)
