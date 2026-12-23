"""Shared environment setup and episode accounting for net experiments."""

import csv
import json
import math
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict


ROOT = Path(__file__).resolve().parents[2]


def evaluation_config(batch, video, task, task_overrides=()):
    with initialize_config_dir(config_dir=str(ROOT / 'cfg'), version_base=None):
        cfg = compose(config_name='train', overrides=[
            f'task={task}', 'algo=mappo_net', f'task.env.num_envs={batch}', 'headless=true',
            f'record_video={str(video).lower()}', 'viewer.eye=[12,-29,20]',
            'viewer.lookat=[4,0,1.5]', 'viewer.resolution=[960,540]', *task_overrides,
        ])
    if video:
        with open_dict(cfg.task.sim):
            cfg.task.sim.enable_scene_query_support = True
    return cfg


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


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


ROUTES = read(ROOT / 'cfg/net/bounded-course.json')


def initialize(cfg, assignments, camera=False):
    from omni_drones.envs.transport.net_domain_env import _DomainNet
    env = _DomainNet(cfg, assignments, camera)
    env.enable_render(False)
    env.set_seed(cfg.seed)
    env.set_routes([OmegaConf.merge(cfg.task, route) for route in ROUTES])
    assert len(env.net_edges) == 60 and env.cfg.task.max_attachment_error == .12 and env.control_dt == .008
    return env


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


def save_csv(path, records):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda row: row['slot']))
