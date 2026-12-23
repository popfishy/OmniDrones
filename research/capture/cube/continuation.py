"""Seal a new cube batch without changing the archived protocol or its deadline."""

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import shutil

from omegaconf import OmegaConf
import torch

from research.capture.cube.audit import stage_evidence
from research.capture.cube.study import ROOT, SOURCES, config, digest, read, write


def freeze_continuation(source, root, start):
    deadline = start + timedelta(hours=8)
    if start.tzinfo is None or not start <= datetime.now().astimezone() < deadline:
        raise ValueError('Expected an active timezone-aware experiment window')
    protocol = read(source / 'protocol.json')
    assert digest(source / 'protocol.json') == read(source / 'protocol-seal.json')['sha256']
    assert digest(source / 'legacy-config.yaml') == protocol['old_config_sha256']
    assert [len(protocol[key]) for key in ('development', 'validation', 'holdout')] == [12, 16, 60]
    courses = read(source / 'secondary-course.json')
    evidence = read(source / 'brake-policies-stage.json')
    folders = [Path(name) for name in evidence['sources']]
    assert evidence == stage_evidence(source, folders, 0, 2)
    assert courses == read(folders[0] / 'routes.json')
    names = ['protocol.json', 'protocol-seal.json', 'legacy-config.yaml', 'brake-policies-stage.json',
             'secondary-course.json', 'SHA256SUMS', 'basic-brake/393216.pt', 'improved-brake/196608.pt']
    hashes = {name: digest(source / name) for name in names}
    for name, checksum in hashes.items():
        if name != 'SHA256SUMS':
            assert any(line.split(maxsplit=1) == [checksum, name] or line.split(maxsplit=1) == [checksum, './' + name]
                       for line in (source / 'SHA256SUMS').read_text().splitlines())
    configs = {}
    for name, improved, gae in [(names[-2], False, .985), (names[-1], True, .998)]:
        weight = source / name
        assert any(Path(item['checkpoint']).resolve() == weight.resolve() and item['sha256'] == hashes[name]
                   for item in evidence['eligible'])
        checkpoint = torch.load(weight, map_location='cpu')
        assert checkpoint['seed'] == protocol['seed'] == 13201 and checkpoint['improved'] == improved
        assert checkpoint['hyperparameters'] == [.999, gae] and checkpoint['level'] == 0
        assert checkpoint['frames'] == int(weight.stem)
        assert all(torch.isfinite(tensor).all() for group in ('actor', 'critic')
                   for tensor in checkpoint['policy'][group].values())
        previous = OmegaConf.load(weight.parent / 'config.yaml')
        current = config(2, previous.task.env.num_envs, protocol['seed'], improved=improved, retain_entry_normal=True)
        current.algo.gae_lambda = gae
        assert previous.algo == current.algo
        differences = {key: [previous.task.get(key), current.task.get(key)] for key in set(previous.task) | set(current.task)
                       if previous.task.get(key) != current.task.get(key)}
        assert set(differences) <= {'tether_visual_radius_m'}, differences
        configs[weight.parent.name] = (current, differences)
    saved = read(source / 'basic-brake/sources.json')
    current_hashes = {name: digest(ROOT / name) for name in (*SOURCES, 'research/capture/cube/continuation.py',
                      'research/capture/cube/audit.py', 'research/capture/cube/record.py')}
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source / 'legacy-config.yaml', root / 'legacy-config.yaml')
    for name, (cfg, differences) in configs.items():
        OmegaConf.save(cfg, root / f'{name}.yaml', resolve=True)
    protocol.update(routes=courses, budget_wallclock_end=deadline.isoformat(), started=start.isoformat(),
                    training_cutoff=(deadline - timedelta(minutes=90)).isoformat(), source_root=str(source),
                    inherited_hashes=hashes, initial_sources=current_hashes,
                    source_changes={key: value for key, value in saved.items() if value != current_hashes.get(key)},
                    task_changes={key: entry[1] for key, entry in configs.items()},
                    config_hashes={name: digest(root / f'{name}.yaml') for name in configs},
                    minimum_shared=2, retain_entry_normal=True)
    write(root / 'protocol.json', protocol)
    write(root / 'protocol-seal.json', {'sha256': digest(root / 'protocol.json')})
    print('SEALED', root, start, deadline, protocol['task_changes'], protocol['source_changes'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--start', type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    freeze_continuation(args.source, args.root, args.start)
