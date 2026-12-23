"""Frozen Isaac Sim experiments for the inert cube and original net."""

import argparse
from datetime import datetime
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
from omegaconf import OmegaConf
from tensordict import TensorDict
import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

from eval_net_gate import evaluation_config
from omni_drones import init_simulation_app


ROOT = Path(__file__).resolve().parents[1]
INTERVAL = 196608
LOW = {}
TRANSITION = {'trajectory': {'staged_speed_profile': True, 'mid_vx_m_s': 2., 'mid_height_m': 3.22,
                             'passage_half_time_s': .7, 'approach_accel_s': 2.2, 'exit_decel_s': 1.4}}
HIGH = {'start_x': -10.8, 'finish_x': 10.8, 'trajectory': {'staged_speed_profile': True,
        'mid_time_s': 6.4, 'final_time_s': 13., 'mid_vx_m_s': 4.9, 'mid_height_m': 3.35,
        'mid_vz_m_s': .25, 'pitch_deg': 12., 'passage_half_time_s': .7, 'approach_accel_s': 2.9, 'exit_decel_s': 2.8}}
SOURCES = ('PLAN.md', 'AGENTS.md', 'cfg/task/NetCaptureCube.yaml', 'cfg/task/NetGate.yaml',
           'omni_drones/envs/transport/net_capture_cube.py', 'omni_drones/envs/transport/cube_grid_contact.py',
           'omni_drones/envs/transport/cube_capture_contract.py', 'omni_drones/envs/transport/net_gate.py',
           'omni_drones/envs/transport/rope_grid_contact.py', 'omni_drones/envs/net_capture/tree_utils.py',
           'omni_drones/envs/transport/suspended_ball_trajectory.py', 'omni_drones/envs/transport/differential_airframe.py',
           'omni_drones/envs/transport/timed_trajectory.py', 'omni_drones/learning/ppo/mappo.py',
           'omni_drones/controllers/lee_position_controller.py', 'scripts/cube_study.py')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def digest(path):
    with path.open('rb') as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def cases(first, count):
    for index in range(count):
        scene = first + index
        vector = np.random.default_rng(scene).uniform(-1., 1., 5)
        jitter = index % 2
        yield dict(scene=scene, group='perturbed' if jitter else 'nominal', offset=(vector[:2] * [.06, .08]).tolist(),
                   target=([0., 0., 3.2] + vector[2:] * [.05, .05, .04] * jitter).tolist())


def freeze(root, backup):
    source = backup / 'quality_reports/26-12-21-net_capture_light_physics/baseline-2ms/config.yaml'
    if not (backup / 'verified-at.txt').is_file():
        raise ValueError('The old task baseline must be backed up and verified first')
    root.mkdir(parents=True, exist_ok=False)
    splits = dict(development=list(cases(1320000, 12)), validation=list(cases(1330000, 16)), holdout=list(cases(1340000, 60)))
    assert len({tuple(row['offset']) for split in splits.values() for row in split}) == 88
    shutil.copy2(source, root / 'legacy-config.yaml')
    protocol = dict(**splits, seed=13201, routes=[LOW, TRANSITION, HIGH], physics_ms=[2, 1], control_ms=8, value_scale=25.,
                    budget_wallclock_end=(backup / 'deadline.txt').read_text().strip(), backup=str(backup),
                    gates={'hover_drift_m': .001, 'fall_error_m': .005, 'force_balance_n': 1e-5,
                           'moment_balance_nm': 1e-5, 'maximum_depth_m': .045, 'empty_shape_rms_m': .075},
                    old_config_sha256=digest(source), held_out_goal=48, held_out_ideal=54)
    write(root / 'protocol.json', protocol)
    write(root / 'protocol-seal.json', {'sha256': digest(root / 'protocol.json')})


def config(ms, count, seed, video=False, improved=False, retain_entry_normal=False, action_std=None):
    cfg = evaluation_config(count, video, 'NetCaptureCube', task_overrides=[f'task.sim.dt={ms / 1000}'])
    cfg.seed = seed
    cfg.algo.gamma = .999
    cfg.algo.gae_lambda = .985
    cfg.algo.actor.lr = .00008
    cfg.algo.action_std_init = action_std if action_std is not None else .14
    OmegaConf.set_struct(cfg, False)
    cfg.task.improved_reward = improved
    cfg.task.retain_entry_normal = retain_entry_normal
    if video:
        cfg.viewer.resolution = [1920, 1080]
    return cfg


def validate_episode_budget(protocol, output):
    deadline = datetime.fromisoformat(protocol['budget_wallclock_end']).timestamp()
    if datetime.now().astimezone().timestamp() >= deadline:
        raise RuntimeError('This experiment has reached its wall-clock deadline')
    if shutil.disk_usage(output).free < 30 * 1024**3:
        raise RuntimeError('Less than 30 GiB available for a new run')


def check_parameters(env, cfg, root):
    old = OmegaConf.load(root / 'legacy-config.yaml').task
    for key in ('ceiling_m', 'field_size', 'max_attachment_error', 'max_virtual_edge_error', 'carrier',
                'suspended_differential', 'assessment', 'drone_model'):
        assert cfg.task[key] == old[key], key
    for key in ('mass_kg', 'support_threshold_n', 'friction', 'net_line_radius_m', 'contact_stiffness_n_m',
                'contact_damping_n_s_m', 'contact_max_force_n'):
        assert cfg.task.target[key] == old.target[key], key
    assert len(env.net_edges) == 60 and env.group.net_rows == env.group.net_cols == 6 and env.group.net_spacing == .25
    assert env.group.attachment_max_force == 2. and env.group.corner_mass * 4 + env.group.node_mass * 32 == .4
    assert env.action_spec.shape[-2:] == (4, 3) and env.control_dt == .008
    masses = env.cube.get_masses()
    torch.testing.assert_close(masses, torch.full_like(masses, .2))
    inertia = env.cube.get_inertias().reshape(-1, 3, 3)
    torch.testing.assert_close(inertia, (torch.eye(3, device=env.device) * (.2 * .4**2 / 6)).expand_as(inertia))


class FixedValueScale(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.register_buffer('scale', torch.tensor(float(scale)))

    def normalize(self, values):
        return values / self.scale

    def denormalize(self, values):
        return values * self.scale

    def update(self, values):
        pass


def make_policy(cfg, env, protocol):
    from omni_drones.learning.ppo.mappo import MAPPO

    policy = MAPPO(cfg.algo, env.observation_spec, env.action_spec, env.reward_spec, env.device)
    policy.value_norm = FixedValueScale(protocol['value_scale']).to(env.device)
    return policy


def setup(env, assignments):
    env.route[:] = env.route.new_tensor([row['route'] for row in assignments])
    env.fixed_offsets = env.formation.new_tensor([row['offset'] for row in assignments])
    env.fixed_targets = env.formation.new_tensor([row['target'] for row in assignments])
    return env.reset()


def rows(state, mask):
    stats = state['stats']
    fields = list(stats.keys())
    columns = torch.cat([stats[key] for key in fields], dim=1)
    ids = mask.nonzero().flatten()
    for slot, values in zip(ids.tolist(), columns[ids].tolist()):
        row = dict(zip(fields, values))
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError(f'Invalid episode statistics at slot {slot}')
        yield dict(slot=slot, **row)


def collect_probe(env):
    trace = []
    env.group.record_dynamics = True
    env.group.collect_coupling_load = True

    def sample(center, rotation, velocity, omega, nodes, node_velocity, force, torque, reaction, depth, comp):
        trace.append(torch.column_stack((center - env.envs_positions, rotation.flatten(1), velocity, omega,
                     (nodes - env.envs_positions[:, None]).flatten(1), node_velocity.flatten(1), force, torque,
                     reaction.flatten(1), depth, comp, env.group.coupling_force.flatten(1),
                     env.group.relative_tip.flatten(1), env.segment.active, env.segment.steps, env.segment.transport)))

    env.probe = sample
    return trace


@torch.inference_mode()
@set_exploration_type(ExplorationType.DETERMINISTIC)
def evaluate(env, assignments, output, actors=(), trace=None, recording=None):
    env.eval()
    state = setup(env, assignments)
    ended = torch.zeros_like(env.released)
    records = []
    if recording:
        recording(0, None, False)
    with (output / 'episodes.jsonl').open('x') as stream:
        for tick in range(1, env.max_episode_length + 1):
            state['agents', 'action'] = env.action_spec.zero()
            for actor, ids in actors:
                inputs = state.select(('agents', 'observation'))[ids]
                state['agents', 'action'][ids] = actor(inputs)['agents', 'action']
            state = env._step(state)
            terminal = state['done'][:, 0] & ~ended
            if terminal.any():
                for row in rows(state, terminal):
                    result = dict(**row, **assignments[row['slot']])
                    records.append(result)
                    stream.write(json.dumps(result, allow_nan=False) + '\n')
                stream.flush()
                ended |= terminal
            if recording:
                recording(tick, records[0] if records else None, bool(terminal[0]))
            elif ended.all():
                break
            if tick % 250 == 0:
                print('EVAL', tick, len(records), flush=True)
    assert len(records) == len(assignments)
    if trace is not None:
        traces = torch.stack(trace).cpu().numpy()
        for record in records:
            slot = record['slot']
            np.save(output / f'physics-{slot:03}.npy', traces[:int(record['episode_len']) * env.substeps, slot])
        write(output / 'physics-fields.json', dict(dt=env.dt, columns='center:3 rotation:9 velocity:3 omega:3 nodes:108 node_velocity:108 '
                    'force:3 torque:3 reaction:108 depth compensation:3 corner_force_on_rope:12 tip:12 active steps transport',
                    edges=env.net_edges.tolist(), corners=env.group.corner_indices.tolist(),
                    time='Entry i is at i*dt before integrating force, event stamp is (i+1)*dt'))
    write(output / 'finished.json', dict(episodes=len(records), complete=sum(row['stage_success'] for row in records),
                                        high=sum(row['high_speed_complete'] for row in records)))
    return records


@torch.no_grad()
def physics_checks(env, protocol, output, assignments):
    starts = [dict(row, route=0) for row in assignments]
    state = setup(env, starts)
    init = env.cube.get_world_poses(clone=True)[0]
    first_time = round(.5 / env.control_dt)
    for _ in range(first_time):
        state['agents', 'action'] = env.action_spec.zero()
        state = env._step(state)
    drift = float((env.cube.get_world_poses(clone=False)[0] - init).norm(dim=1).max())
    assert not env.released.any()
    assert drift <= protocol['gates']['hover_drift_m'], drift
    env.released[0] = True
    initial = env.cube.get_world_poses(clone=True)[0]
    initial_v = env.cube.get_velocities(clone=True)
    duration_ticks = round(.2 / env.control_dt)
    for _ in range(duration_ticks):
        state['agents', 'action'] = env.action_spec.zero()
        state = env._step(state)
    duration = duration_ticks * env.control_dt
    final = env.cube.get_world_poses(clone=True)[0]
    fall_error = float((final[0] - initial[0] - initial_v[0, :3] * duration
                        - .5 * duration**2 * env.formation.new_tensor(env.cfg.sim.gravity)).norm())
    assert fall_error <= protocol['gates']['fall_error_m'], fall_error
    ids = env.route.new_tensor([0])
    env.reset(TensorDict({'_reset': (torch.arange(env.num_envs, device=env.device) == 0)[:, None]}, env.batch_size))
    after = env.cube.get_world_poses(clone=True)[0]
    assert not env.released[ids].any()
    torch.testing.assert_close(after[1:], final[1:], atol=0., rtol=0.)
    write(output / 'independent-checks.json', dict(max_hover_drift_m=drift, fall_error_m=fall_error,
                hover_time_s=first_time * env.control_dt, fall_time_s=duration, separate_reset=True, mass_kg=.2, side_m=.4))


def train_sample(env, ids, level, generator):
    unit = torch.rand((len(ids), 6), generator=generator, device=env.device)
    previous = (unit[:, 0] * level / .30).long().clamp_max(max(level - 1, 0))
    env.route[ids] = torch.where(unit[:, 0] < .30, previous, level)
    env.fixed_offsets[ids] = (unit[:, 1:3] * 2 - 1) * unit.new_tensor([.06, .08])
    env.fixed_targets[ids] = env.initial_cube + (unit[:, 3:] * 2 - 1) * unit.new_tensor([.05, .05, .04])


@torch.no_grad()
@set_exploration_type(ExplorationType.RANDOM)
def rollout(env, policy, state, length, frames, level, generator, stream, depth_limit):
    transitions = []
    maximum_depth = 0.
    for index in range(length):
        transition = state.select(('agents', 'observation'), ('agents', 'observation_central'))
        transition['is_init'] = (env.progress_buf == 0)[:, None]
        policy(transition)
        state = env._step(transition)
        observed_depth = float(env.peak_depth.max())
        if observed_depth > depth_limit:
            slot = int(env.peak_depth.argmax())
            write(Path(stream.name).parent / 'depth-stop.json', dict(slot=slot, route=int(env.route[slot]),
                  frame=frames + env.num_envs * (index + 1), step=int(env.progress_buf[slot]),
                  peak_depth_m=observed_depth, limit_m=depth_limit, offset=env.fixed_offsets[slot].tolist(),
                  target=env.fixed_targets[slot].tolist(), first_contact_s=float(env.first_contact[slot]),
                  speed_m_s=float(env.contact_speed[slot]), action=env.last_action[slot].tolist(),
                  residual_m=env.residual[slot].tolist(), cube_position=env.cube_position[slot].tolist(),
                  net_center=env.net_center[slot].tolist()))
            raise RuntimeError(f'Training contact-depth gate exceeded at frame {frames + env.num_envs * (index + 1)}: '
                               f'{observed_depth:.6f} m > {depth_limit:.6f} m')
        maximum_depth = max(maximum_depth, observed_depth)
        transition['next'] = state.select(('agents', 'observation_central'), ('agents', 'reward'))
        transition['next', 'terminated'] = state['done']
        transitions.append(transition)
        mask = state['done'][:, 0]
        if mask.any():
            for result in rows(state, mask):
                stream.write(json.dumps(dict(**result, route=int(env.route[result['slot']]),
                                             frames=frames + env.num_envs * (index + 1)), allow_nan=False) + '\n')
            stream.flush()
            train_sample(env, mask.nonzero().flatten(), level, generator)
            state = env.reset(TensorDict({'_reset': mask[:, None]}, batch_size=env.batch_size, device=env.device))
    return torch.stack(transitions, dim=1).contiguous(), state, maximum_depth


def train(env, cfg, args, protocol, output):
    env.train()
    policy = make_policy(cfg, env, protocol)
    length = int(cfg.algo.train_every)
    update_size = length * env.num_envs
    if args.frames % update_size:
        raise ValueError('Training budget must contain complete rollout batches')
    generator = torch.Generator(device=env.device).manual_seed(cfg.seed + 1)
    frames = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        if checkpoint['seed'] != cfg.seed or checkpoint['improved'] != args.improved:
            raise ValueError('Resume must preserve seed and reward mode')
        if checkpoint.get('hyperparameters', [cfg.algo.gamma, cfg.algo.gae_lambda]) != [cfg.algo.gamma, cfg.algo.gae_lambda]:
            raise ValueError('Resume must preserve reward discount and GAE settings')
        policy.load_state_dict(checkpoint['policy'])
        generator.set_state(checkpoint['generator'])
        torch.set_rng_state(checkpoint['torch_rng'])
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        frames = checkpoint['frames']
        write(output / 'resume.json', dict(checkpoint=str(args.resume), sha256=digest(args.resume), rollout_reset=True,
              frames=frames, policy_fields=list(checkpoint['policy']), restored_rng=['generator', 'torch_rng', 'cuda_rng'],
              stage_evidence=digest(args.stage_evidence) if args.stage_evidence else None))
    env.fixed_offsets = env.formation.new_zeros((env.num_envs, 2))
    env.fixed_targets = env.formation.new_zeros((env.num_envs, 3))
    train_sample(env, torch.arange(env.num_envs, device=env.device), args.level, generator)
    state = env.reset()
    start = time.monotonic()
    checkpoint_interval = max(1, INTERVAL // update_size) * update_size
    start_frame = frames
    with (output / 'episodes.jsonl').open('x') as episodes, (output / 'metrics.jsonl').open('x') as metrics:
        while frames < start_frame + args.frames:
            if (shutil.disk_usage(output).free < 30 * 1024**3 or
                    datetime.now().astimezone().timestamp() >= datetime.fromisoformat(protocol['budget_wallclock_end']).timestamp() - 5400):
                break
            data, state, depth = rollout(env, policy, state, length, frames, args.level, generator, episodes,
                                         protocol['gates']['maximum_depth_m'])
            result = policy.train_op(data)
            frames += update_size
            if not math.isfinite(result.get('explained_var', 0.)):
                result['explained_var'] = None
            if any(not math.isfinite(value) for value in result.values() if value is not None):
                raise ValueError(f'Non-finite optimizer diagnostics at frame {frames}')
            metrics.write(json.dumps(dict(frames=frames, elapsed_s=time.monotonic() - start, maximum_depth_m=depth,
                                          **result), allow_nan=False) + '\n')
            metrics.flush()
            if (frames - start_frame) % checkpoint_interval == 0 or frames == start_frame + args.frames:
                save_checkpoint(output, frames, cfg, args, policy, generator)
            if (frames - start_frame) % (update_size * 8) == 0:
                print('TRAIN', frames, round(time.monotonic() - start, 1), flush=True)
    if frames > start_frame and not (output / f'{frames}.pt').exists():
        save_checkpoint(output, frames, cfg, args, policy, generator)
    write(output / 'finished.json', dict(frames=frames, frames_this_run=frames - start_frame, seconds=time.monotonic() - start))


def save_checkpoint(output, frames, cfg, args, policy, generator):
    temp = output / 'checkpoint.tmp'
    torch.save(dict(frames=frames, seed=cfg.seed, improved=args.improved, level=args.level,
                    hyperparameters=[cfg.algo.gamma, cfg.algo.gae_lambda],
                    policy=policy.state_dict(), generator=generator.get_state(), torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all()), temp)
    temp.replace(output / f'{frames}.pt')


def run(args):
    root = args.root
    protocol = read(root / 'protocol.json')
    validate_episode_budget(protocol, root)
    assert digest(root / 'protocol.json') == read(root / 'protocol-seal.json')['sha256']
    assert digest(root / 'legacy-config.yaml') == protocol['old_config_sha256']
    routes = read(args.routes) if args.routes else protocol['routes']
    weights = dict(item.split('=', 1) for item in args.weight)
    cases_for_run = []
    if args.phase == 'holdout':
        selection = read(root / 'frozen.json')
        assert all(digest(ROOT / name) == checksum for name, checksum in selection['sources'].items())
        assert selection['protocol'] == digest(root / 'protocol.json')
        assert not args.routes and not weights
        routes = selection['routes']
        args.retain_entry_normal = selection['retain_entry_normal']
        weights = {method: item['path'] for method, item in selection['weights'].items()}
        assert all(digest(Path(path)) == selection['weights'][method]['sha256'] for method, path in weights.items())
    if args.phase == 'train':
        gates = [read(path) for path in args.gate or [root / 'physics-audit.json']]
        assert args.ms == 2 and all(gate['train_allowed'] for gate in gates)
        for gate in gates:
            assert all(digest(ROOT / name) == checksum for name, checksum in gate['sources'].items())
            assert args.retain_entry_normal == gate['retain_entry_normal']
        assert args.level < len(routes) and all(any(route in gate['routes'] for gate in gates) for route in routes[:args.level + 1])
        if args.level > 0:
            if not args.stage_evidence or not args.resume:
                raise ValueError('Curriculum advancement requires validation evidence and a checkpoint')
            evidence = read(args.stage_evidence)
            assert evidence['route'] == args.level - 1 and evidence['advancement_allowed']
            assert any(Path(item['checkpoint']).resolve() == args.resume.resolve() and item['sha256'] == digest(args.resume)
                       for item in evidence['eligible'])
        output = root / args.name
    else:
        split = 'holdout' if args.phase == 'holdout' else args.split
        case_list = protocol[split]
        if args.phase == 'physics':
            case_list = case_list[:4]
        route_ids = [args.route] if args.route is not None else range(len(routes))
        if args.phase == 'holdout':
            assert args.route is None
            route_ids = [len(routes) - 1]
        cases_for_run = [dict(**case, route=route, method=method)
                         for route, method, case in product(route_ids, ['anti', *weights], case_list)]
        output = root / f'{args.name}-{args.ms}ms'
    output.mkdir(exist_ok=False)
    cfg = config(args.ms, len(cases_for_run) or args.envs, args.seed or protocol['seed'], improved=args.improved,
                 retain_entry_normal=args.retain_entry_normal, action_std=args.action_std)
    if args.gamma is not None:
        cfg.algo.gamma = args.gamma
    if args.gae_lambda is not None:
        cfg.algo.gae_lambda = args.gae_lambda
    OmegaConf.save(cfg, output / 'config.yaml', resolve=True)
    write(output / 'routes.json', routes)
    write(output / 'assignments.json', cases_for_run)
    write(output / 'weights.json', weights)
    write(output / 'sources.json', {name: digest(ROOT / name) for name in SOURCES})
    app = init_simulation_app(cfg)
    try:
        from omni_drones.envs.isaac_env import IsaacEnv

        env = IsaacEnv.REGISTRY['NetCaptureCube'](cfg, headless=True)
        env.set_seed(cfg.seed)
        env.enable_render(False)
        env.set_routes([OmegaConf.merge(cfg.task, route) for route in routes])
        check_parameters(env, cfg, root)
        if args.phase == 'train':
            train(env, cfg, args, protocol, output)
        else:
            actors = []
            for method, path in weights.items():
                policy = make_policy(cfg, env, protocol)
                policy.actor.load_state_dict(torch.load(path, map_location='cpu')['policy']['actor'])
                ids = env.route.new_tensor([slot for slot, row in enumerate(cases_for_run) if row['method'] == method])
                actors.append((policy.actor.eval(), ids))
            if args.phase == 'physics':
                physics_checks(env, protocol, output, cases_for_run)
            trace = collect_probe(env) if args.phase == 'physics' else None
            evaluate(env, cases_for_run, output, actors, trace)
        print('COMPLETE', output, flush=True)
    except BaseException:
        (output / 'error.txt').write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('phase', choices=('freeze', 'physics', 'train', 'development', 'holdout'))
    parser.add_argument('--backup', type=Path)
    parser.add_argument('--name')
    parser.add_argument('--ms', type=int, choices=(1, 2), default=2)
    parser.add_argument('--envs', type=int, default=64)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--action-std', type=float)
    parser.add_argument('--gamma', type=float)
    parser.add_argument('--gae-lambda', type=float)
    parser.add_argument('--frames', type=int, default=INTERVAL)
    parser.add_argument('--level', type=int, choices=(0, 1, 2), default=0)
    parser.add_argument('--improved', action='store_true')
    parser.add_argument('--retain-entry-normal', action='store_true')
    parser.add_argument('--routes', type=Path)
    parser.add_argument('--route', type=int)
    parser.add_argument('--split', choices=('development', 'validation'), default='development')
    parser.add_argument('--weight', action='append', default=[])
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--gate', type=Path, action='append', default=[])
    parser.add_argument('--stage-evidence', type=Path)
    args = parser.parse_args()
    args.name = args.name or args.phase
    if args.phase == 'freeze':
        freeze(args.root, args.backup.resolve())
    else:
        run(args)
