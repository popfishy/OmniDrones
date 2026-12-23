"""Train or evaluate one recurrent residual on a fresh batch of Isaac episodes."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import traceback

import torch
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type

from research.common.scenarios import sample
from research.common.runtime import config, rows, save_csv, start, write
from omni_drones import init_simulation_app
from research.capture.generalization.run import ORIGINAL, result
from research.capture.adaptive.analyze import read as read_scores
from research.capture.adaptive.preshape import prepare
from research.capture.adaptive.stability import SLIP, WEIGHT, SEED, initialize, load


AMPLITUDES = (-1., 0., 1., 8., 32.)


def cases_for(phase, iteration):
    if phase == 'train':
        base = 4100000 + iteration * 1000
        groups = [(5, 96), (0, 12), (-1, 12)]
    elif phase == 'dev':
        base = 3650000
        groups = [(5, 36), (0, 9), (-1, 9)]
    else:
        base = 3800000
        groups = [(1, 24), (2, 24), (3, 24), (4, 24), (5, 60), (0, 20), (-1, 16)]
    cases = []
    for stage, size in groups:
        for index in range(size):
            cases.append(dict(sample(base + len(cases), stage, index), variant=0))
    return cases


@torch.no_grad()
def collect(env, cases, network, training, no_residual=False, compare=False, amplitude=False):
    env.eval()
    state = start(env, cases)
    ended = torch.zeros_like(env.released)
    hidden = None
    records, rollout, states = [], [], []
    recurrent = torch.tensor([case['variant'] == 3 for case in cases], device=env.device)
    if amplitude:
        factors = env.formation.new_tensor([row['factor'] for row in cases])[:, None, None]
    for index in range(env.max_episode_length):
        valid = ~ended
        obs = state['agents', 'observation'].masked_fill(ended[:, None, None], 0.)
        central = state['agents', 'observation_central'].masked_fill(ended[:, None], 0.)
        if index % 64 == 0:
            states.append(hidden)
        distribution, hidden, _ = network(obs[None], hidden)
        raw = distribution.sample() if training else distribution.mean
        action = raw[0].tanh()
        if compare:
            action = torch.where(recurrent[:, None, None], action, network.base(obs)[0].tanh())
        if amplitude:
            base = network.base(obs)[0]
            shift = ((raw[0] - base) * factors).clamp(-.15, .15)
            action = torch.where(factors < 0, 0., (base + shift).tanh())
        state['agents', 'action'] = torch.zeros_like(action) if no_residual else action
        interrupted = env.segment.interruptions.clone()
        state = env._step(state)
        terminal = state['done'][:, 0] & valid
        if training:
            failures = torch.stack([env.depth_stop, env.failures[:, 5], env.failures[:, 6],
                                    env.failures[:, 0], (interrupted == 0) & (env.segment.interruptions > 0)], dim=1)
            reward = state['agents', 'reward'].squeeze(-1).masked_fill(ended[:, None], 0.)
            reward -= 25. * (terminal & state['stats', 'stage_success'][:, 0].bool()
                            & (env.route > 0) & (env.contact_speed <= 4.5))[:, None]
            rollout.append((obs, central, raw[0], distribution.log_prob(raw).sum(-1)[0],
                            network.critic(central).squeeze(-1), reward, failures, valid))
        if terminal.any():
            for row in rows(state, terminal):
                records.append(result(env, row, cases[row['slot']]))
            ended |= terminal
            hidden = hidden.masked_fill(ended.repeat_interleave(4)[None, :, None], 0.)
        if ended.all():
            break
    if len(records) != len(cases):
        raise RuntimeError('Incomplete batch')
    if training:
        return records, [torch.stack(values) for values in zip(*rollout)] + [states]
    return records, None


@torch.no_grad()
def verify_base(policy, network, device):
    probe = torch.linspace(-1., 1., 8 * 73, device=device).reshape(2, 4, 73)
    state = TensorDict({'agents': {'observation': probe}}, batch_size=[2], device=device)
    with set_exploration_type(ExplorationType.DETERMINISTIC):
        reference = policy.actor(state)['agents', 'action']
    actual = network(probe[None])[0].mean[0].tanh()
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)


def execute(args, cases, cfg, stem):
    from omni_drones.learning.recurrent_residual_mappo import RecurrentResidual
    controller = dict(SLIP, smooth='z') if args.smooth_z else SLIP
    variants = [({}, {} if args.plain else controller)]
    settings = [(args.height, args.gain)]
    if args.compare:
        variants = [({}, {}), ({}, SLIP), ({}, controller), ({}, controller)]
        settings = [(0., False), (0., False), *settings, *settings]
    if args.amplitude:
        variants = variants * len(AMPLITUDES)
        settings = settings * len(AMPLITUDES)
    env = initialize(cfg, cases, variants)
    prepare(env, cases, settings)
    weight = ORIGINAL if args.basic else WEIGHT
    policy, original = load(cfg, env, weight)
    torch.manual_seed(SEED + args.iteration)
    network = RecurrentResidual(policy).to(env.device)
    verify_base(policy, network, env.device)
    optimizer = torch.optim.Adam([{'params': network.critic.parameters(), 'lr': .0005},
        {'params': [*network.memory.parameters(), *network.correction.parameters(), *network.risk.parameters()],
         'lr': .00008}])
    added = 0
    if args.resume:
        previous = torch.load(args.resume, map_location=env.device)
        network.load_state_dict(previous['network'])
        optimizer.load_state_dict(previous['optimizer'])
        added = previous['added']
        if args.phase == 'train' and args.iteration <= previous['iteration']:
            raise ValueError('Resume requires a fresh training batch')
        if previous['settings'] != [args.height, args.gain] or previous.get('smooth_z', False) != args.smooth_z:
            raise ValueError('Checkpoint and controller settings differ')
    training = args.phase == 'train'
    records, rollout = collect(env, cases, network, training, args.zero, args.compare, args.amplitude)
    save_csv(args.output / f'{stem}.csv', records)
    report = dict(phase=args.phase, original=original, settings=[args.height, args.gain], smooth_z=args.smooth_z,
                  iteration=args.iteration, ms=args.ms, resume=str(args.resume), seed=SEED + args.iteration,
                  zero=args.zero, plain=args.plain, weight=str(weight), added_before=added,
                  comparison=['plain', 'slip', 'control', 'recurrent'] if args.compare else None,
                  passed=sum(row['passed'] for row in records))
    if args.amplitude:
        report['comparison'] = ['zero', 'control', 'gru', 'gru_x8', 'gru_x32']
    if training:
        report['losses'] = network.optimize(rollout, optimizer, epochs=3)
        added += int(rollout[7].sum())
        if not all(torch.isfinite(parameter).all() for parameter in network.parameters()):
            raise RuntimeError('Nonfinite policy')
        report.update(added=added, allocated=len(rollout[0]) * len(cases))
        temporary = args.output / f'{stem}.tmp'
        torch.save(dict(network=network.state_dict(), optimizer=optimizer.state_dict(), original=original,
                        added=added, iteration=args.iteration, settings=report['settings'], smooth_z=args.smooth_z), temporary)
        temporary.replace(args.output / 'latest.pt')
    write(args.output / f'{stem}.json', report)
    print('COMPLETE', report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['train', 'dev', 'test'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--iteration', type=int, default=0)
    parser.add_argument('--ms', type=int, choices=[1, 2], default=2)
    parser.add_argument('--height', type=float, choices=[0., .5, 1.], default=0.)
    gain = parser.add_mutually_exclusive_group()
    gain.add_argument('--unload', dest='gain', action='store_const', const=1.)
    gain.add_argument('--gain', type=float, choices=[0., 1., 1.5, 2., 3.])
    parser.set_defaults(gain=0.)
    parser.add_argument('--smooth-z', action='store_true')
    parser.add_argument('--zero', action='store_true')
    parser.add_argument('--plain', action='store_true')
    parser.add_argument('--basic', action='store_true')
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--compare', action='store_true')
    comparison.add_argument('--amplitude', action='store_true')
    parser.add_argument('--transport', type=Path, nargs=2, metavar=('TWO_MS', 'ONE_MS'))
    args = parser.parse_args()
    if args.plain and (args.smooth_z or args.height or args.gain):
        parser.error('Plain baselines do not use additional control')
    if args.phase == 'train' and (args.ms != 2 or args.zero or args.basic or args.plain):
        parser.error('Training requires a stochastic policy with 2 ms physics')
    if args.resume and (args.zero or args.basic):
        parser.error('Cannot combine a recurrent checkpoint with a different policy')
    if (args.compare or args.amplitude) and (not args.resume or args.phase != 'dev' or args.plain):
        parser.error('Paired comparison requires dev, a checkpoint and slip control')
    if args.phase == 'test' or (args.phase == 'train' and args.iteration):
        if not args.transport:
            parser.error('Supply both independent transport results before expanding training or testing')
        first, second = [json.loads(path.read_text()) for path in args.transport]
        if any(item['phase'] != 'validation' or item['count'] != 60 or item['passed'] < 54
               for item in (first, second)) or [first['ms'], second['ms']] != [2, 1] or any(
                first.get(key) != second.get(key) for key in ('base', 'method', 'lift', 'bias', 'gentle', 'gain')):
            parser.error('Transport evidence must be paired and pass in both steps')
        for path, info in zip(args.transport, (first, second)):
            _, _, entries = read_scores(path.with_suffix('.csv'))
            if sum(row['won'] for row in entries.values()) != info['passed']:
                parser.error('Transport results disagree with the episode scores')
    if not 0 <= args.iteration < 1000:
        parser.error('Invalid iteration')
    args.output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output).free < 30 * 1024**3:
        raise RuntimeError('Insufficient disk space')
    if args.phase == 'train' and (args.output / 'latest.pt').exists() and not args.resume:
        parser.error('Refusing to replace a prior run without --resume')
    if args.phase == 'train' and args.iteration > 0 and not args.resume:
        parser.error('Continuation requires --resume')
    stem = f'{args.phase}-{args.iteration}-{args.ms}ms-{datetime.now().strftime("%H%M%S-%f")}'
    os.environ['DISPLAY'] = ''
    cases = cases_for(args.phase, args.iteration)
    if args.compare:
        cases = [dict(case, variant=variant, route=2 + variant if case['route'] else 0)
                 for variant in range(4) for case in cases]
    if args.amplitude:
        cases = [dict(case, variant=index, factor=factor, route=2 + index if case['route'] else 0)
                 for index, factor in enumerate(AMPLITUDES) for case in cases]
    cfg = config(args.ms, len(cases), SEED, retain_entry_normal=True)
    app = init_simulation_app(cfg)
    try:
        execute(args, cases, cfg, stem)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    main()
