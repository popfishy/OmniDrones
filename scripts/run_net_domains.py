"""One fresh mixed-geometry batch per Isaac Sim process, no reset recycling."""

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import traceback

import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type

from cube_study import ROOT, config, init_simulation_app, make_policy, read, rows, setup, write
from net_domains import SEED, batch


SOURCE = ROOT / 'quality_reports/26-12-22-net_capture_cube'
OUT = ROOT / 'quality_reports/26-12-22-net_generalization'
ORIGINAL = SOURCE / 'basic-bounded/786432.pt'
ROUTES = read(SOURCE / 'bounded-course.json')


def initialize(cfg, assignments, camera=False):
    from net_domain_env import _DomainNet
    env = _DomainNet(cfg, assignments, camera)
    env.enable_render(False)
    env.set_seed(cfg.seed)
    env.set_routes([OmegaConf.merge(cfg.task, route) for route in ROUTES])
    assert len(env.net_edges) == 60 and env.cfg.task.max_attachment_error == .12 and env.control_dt == .008
    return env


def load(cfg, env, path, training=False):
    policy = make_policy(cfg, env, {'value_scale': 25})
    checkpoint = torch.load(path, map_location='cpu')
    assert checkpoint['seed'] == SEED and checkpoint['hyperparameters'] == [.999, .985] and not checkpoint['improved']
    policy.load_state_dict(checkpoint['policy'])
    if training:
        torch.set_rng_state(checkpoint['torch_rng'])
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    else:
        policy.actor.eval()
    return policy, checkpoint['frames']


def start(env, assignments):
    state = setup(env, assignments)
    altitude = env.drone.pos[..., 2].clone()
    torch.testing.assert_close(altitude - altitude.mean(1, keepdim=True), env.heights, atol=.0001, rtol=0.)
    torch.testing.assert_close(env.net_center[:, :2], env.start_xy, atol=.0002, rtol=0.)
    torch.testing.assert_close(env.cube_position, env.fixed_targets, atol=.0001, rtol=0.)
    torch.testing.assert_close((env.cube_rotation * env.initial_rotation).sum(1).abs(), torch.ones_like(env.start_z))
    assert env.attachment_error.max() < .0002 and env.virtual_error.max() < .005 and env.finite.all()
    for slot, case in enumerate(assignments):
        case.update(reset_z=altitude[slot].tolist(), reset_span_m=float(altitude[slot].max() - altitude[slot].min()),
                    reset_tip_m=float(env.attachment_error[slot]), reset_mesh_m=float(env.virtual_error[slot]))
    return state


def result(env, row, case):
    slot = row['slot']
    assert not row['stage_success'] or (row['support_s'] >= .5 and row['transport_m'] >= 1 and row['recovery_s'] >= .25
                                          and row['episode_len'] * env.control_dt >= float(env.route_end[case['route']]) - 1e-5)
    return dict(**case, **row, touch_span_m=float(env.touch_span[slot]), first_loss_s=float(env.loss_time[slot]),
                peak_mesh_m=float(env.max_virtual[slot]), depth_stop_s=float(env.stop_time[slot]),
                passed=int(row['high_speed_complete'] if case['route'] else row['stage_success']))


def save_csv(path, records):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda row: row['slot']))


@torch.no_grad()
@set_exploration_type(ExplorationType.RANDOM)
def collect(env, policy, state, ended, records, assignments, length):
    transitions = []
    active = ~ended.clone()
    for _ in range(length):
        transition = state.select(('agents', 'observation'), ('agents', 'observation_central'))
        transition['is_init'] = ((env.progress_buf == 0) | ended)[:, None]
        policy(transition)
        state = env._step(transition)
        transition['next'] = state.select(('agents', 'observation_central'), ('agents', 'reward'))
        transition['next', 'terminated'] = state['done'] | ended[:, None]
        transition['next', 'agents', 'reward'] = torch.where(ended[:, None, None],
                policy.value_norm.denormalize(transition['state_value']), transition['next', 'agents', 'reward'])
        transitions.append(transition)
        terminal = state['done'][:, 0] & ~ended
        if terminal.any():
            active &= ~(terminal & env.depth_stop)
            for row in rows(state, terminal):
                records.append(result(env, row, assignments[row['slot']]))
            ended |= terminal
            if ended.all():
                break
    data = torch.stack(transitions, dim=1).contiguous()[active]
    return data, state


def train(env, assignments, cfg, policy, frames, name, output=OUT):
    assert abs(env.dt - .002) < 1e-8
    env.train()
    state = start(env, assignments)
    ended = torch.zeros_like(env.released)
    records = []
    added = 0
    length = cfg.algo.train_every
    with (output / 'updates.jsonl').open('a') as stream:
        for tick in range(0, env.max_episode_length, length):
            data, state = collect(env, policy, state, ended, records, assignments, min(length, env.max_episode_length - tick))
            valid = int((~data['is_init']).sum())
            if valid >= cfg.algo.num_minibatches:
                metrics = policy.train_op(data)
                added += valid
                assert all(math.isfinite(metrics[key]) for key in ('policy_loss', 'value_loss', 'entropy'))
                record = dict(batch=name, tick=tick + data.shape[1], samples=added, finished=len(records),
                              **{key: metrics[key] for key in ('policy_loss', 'value_loss', 'entropy', 'action/mean')})
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
            if ended.all():
                break
    assert len(records) == len(assignments) and added > 0
    assert all(torch.isfinite(parameter).all() for module in [policy.actor, policy.critic] for parameter in module.parameters())
    temp = output / 'current.tmp'
    torch.save(dict(seed=SEED, frames=frames + added, added=added, batch=name, improved=False, level=2,
                    hyperparameters=[cfg.algo.gamma, cfg.algo.gae_lambda], policy=policy.state_dict(),
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), temp)
    temp.replace(output / 'latest.pt')
    print('TRAINED', name, added, 'total', frames + added, flush=True)
    return records


@torch.no_grad()
@set_exploration_type(ExplorationType.DETERMINISTIC)
def evaluate(env, assignments, actor, recording=None, check=False, output=OUT):
    env.eval()
    state = start(env, assignments)
    ended = torch.zeros_like(env.released)
    records = []
    if recording:
        recording(0, None, False)
    if check:
        maximum = env.formation.new_zeros(4)
        initial = env.cube.get_world_poses(clone=True)[0]
        latched = torch.zeros_like(ended)

        def probe(center, rotation, velocity, omega, nodes, speeds, force, torque, reaction, depth, compensation):
            valid = ~ended & ~env.depth_stop
            active = env.released & valid
            drift = (center - initial).norm(dim=1) * valid * ~latched
            balance = (reaction.sum(1) + force).norm(dim=1) * valid
            moment = (torch.linalg.cross(nodes - center[:, None], reaction).sum(1) + torque).norm(dim=1) * valid
            incorrect = ((latched | (force.norm(dim=1) >= .04)) != env.released) & valid
            error = (compensation - env.gravity_comp * ~env.released[:, None]).norm(dim=1) * valid + incorrect
            maximum.copy_(torch.maximum(maximum, torch.stack([value.max() for value in (drift, balance, moment, error)])))
            latched.logical_or_(active)

        env.probe = probe
    for tick in range(1, env.max_episode_length + 1):
        state['agents', 'action'] = (env.action_spec.zero() if actor is None else
                                     actor(state.select(('agents', 'observation')))['agents', 'action'])
        state = env._step(state)
        terminal = state['done'][:, 0] & ~ended
        if terminal.any():
            for row in rows(state, terminal):
                records.append(result(env, row, assignments[row['slot']]))
            ended |= terminal
        if recording:
            recording(tick, records[0] if records else None, bool(terminal[0]))
        elif ended.all():
            break
        if tick % 400 == 0:
            print('EVAL', tick, len(records), flush=True)
    assert len(records) == len(assignments)
    if check:
        env.probe = None
        before = env.cube.get_world_poses(clone=True)[0]
        mask = torch.arange(env.num_envs, device=env.device) == 0
        env.reset(TensorDict({'_reset': mask[:, None]}, env.batch_size, device=env.device))
        torch.testing.assert_close(env.cube.get_world_poses(clone=True)[0][1:], before[1:], rtol=0., atol=0.)
        assert not env.released[0] and not env.segment.active[0]
        print('CHECK drift, force, moment, release', maximum.tolist(), flush=True)
        assert (maximum <= maximum.new_tensor([.001, 1e-5, 1e-5, 1e-6])).all()
        write(output / f'check-{round(env.dt * 1000)}ms.json', dict(zip(
            ('hover_drift_m', 'balance_n', 'moment_nm', 'release_error', 'isolated_reset'), [*maximum.tolist(), True])))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['check', 'train', 'dev', 'test'])
    parser.add_argument('--stage', type=int, default=0)
    parser.add_argument('--iteration', type=int, default=0)
    parser.add_argument('--ms', type=int, choices=[1, 2], default=2)
    parser.add_argument('--method', choices=['original', 'latest', 'best', 'zero'], default='original')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    if root == OUT.resolve():
        parser.error('Use a new directory instead of writing to the published batch')
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free <= 30 * 1024**3:
        parser.error('At least 30 GiB of free space is required')
    assignments = batch(args.phase, args.stage, args.iteration)
    name = args.phase + (f'-s{args.stage}-{args.iteration}' if args.stage else '') + f'-{args.method}-{args.ms}ms'
    output = root / f'{name}.csv'
    assert not output.exists(), output
    cfg = config(args.ms, len(assignments), SEED, retain_entry_normal=True)
    app = init_simulation_app(cfg)
    try:
        env = initialize(cfg, assignments)
        policy = None
        if args.method != 'zero':
            weight = ORIGINAL if args.method == 'original' else root / f'{args.method}.pt'
            policy, frames = load(cfg, env, weight, args.phase == 'train')
        if args.phase == 'train':
            records = train(env, assignments, cfg, policy, frames, name, root)
        else:
            records = evaluate(env, assignments, policy.actor if policy else None, check=args.phase == 'check', output=root)
        save_csv(output, records)
        print('COMPLETE', name, 'passed', sum(row['passed'] for row in records), 'of', len(records),
              'stops', sum(row['depth_stop_s'] > 0 for row in records), 'peak', max(row['peak_depth_m'] for row in records), flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    main()
