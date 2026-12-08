"""Measure the loaded forest assembly in open space at several width commands."""

import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.interpolate import make_interp_spline

from eval_net_forest import ForestTrajectory, save_csv, save_json
from eval_net_gate import evaluation_config
from forest_planning_transport.forest_course import ForestPath
from omni_drones import init_simulation_app


def measurement_route(task, scale, turn):
    # The obstacle array has a distant sentinel for the clearance reduction.
    # The environment below does not create a prim for it.
    layout = {'measurement': True, 'cylinders': [[100., 100., 0.3, 6.2]]}
    x = np.array([task.start_x, -15., -10., -7., -3., 1., 5., 10., 14., task.finish_x])
    y = turn * np.array([0., 0., 0., 0., 0.32, 0.91, 0.81, 0.17, 0., 0.])
    path = ForestPath(task, layout, np.column_stack((x, y)))
    phases = np.interp([-12., -8., 5., 11.], x, path.control_distance)
    ramps = np.linspace(0., path.length, 6001)
    before = np.clip((ramps-phases[0])/(phases[1]-phases[0]), 0., 1.)
    after = np.clip((ramps-phases[2])/(phases[3]-phases[2]), 0., 1.)
    down = before**3 * (10. - 15.*before + 6.*before**2)
    up = after**3 * (10. - 15.*after + 6.*after**2)
    path.width_spline = make_interp_spline(ramps, 1.-(1.-scale)*(down-up), k=3)
    return layout, ForestTrajectory(path, task)


@torch.inference_mode()
def measure(env, runs):
    trials = []
    traces = []
    left, right = (0, 1), (2, 3)
    for trial in range(runs):
        phase = (-1)**trial
        signs = env.formation.new_tensor([(-1)**i for i in range(env.num_envs)])
        env.fixed_starts = torch.stack((env.cfg.task.start_x + signs * 0.09 * phase,
                                        signs * 0.11 * phase), dim=1)
        state = env.reset()
        assert env.finite.all(), 'Non-finite state at reset'
        done = torch.zeros_like(state['done'][:, 0])
        for step in range(env.max_episode_length + 1):
            lower = env.current_min.amin(1) - env.net_center
            upper = env.current_max.amax(1) - env.net_center
            drone = (env.current_min[:, :4] + env.current_max[:, :4]) / 2 - env.net_center[:, None, :]
            pairs = (drone[:, left] - drone[:, right]).norm(dim=-1)
            xy = env.net_center[:, :2]
            error = xy-env.reference_position[:, :2]
            data = torch.column_stack((xy, env.filtered_velocity[:, :2], upper-lower, lower, upper,
                                       pairs, env.spacing, env.attachment_error, env.virtual_error,
                                       env.width_table[:, step], error, drone[:, :, :2].flatten(1)))
            names = ('net_x', 'net_y', 'vel_x', 'vel_y', 'length', 'width', 'height',
                     'min_x', 'min_y', 'min_z', 'max_x', 'max_y', 'max_z', 'pair_0_2', 'pair_1_3',
                     'min_spacing', 'attachment', 'edge_stretch', 'command_scale', 'error_x', 'error_y',
                     *(f'drone_{i}_{a}' for i in range(4) for a in 'xy'))
            done_list = done.tolist()
            traces.extend(dict(trial=trial, env=i, step=step, time_s=step*env.dt, **dict(zip(names, row)))
                          for i, row in enumerate(data.cpu().tolist()) if not done_list[i])
            just_done = state['done'][:, 0] & ~done
            for i in just_done.nonzero().flatten().tolist():
                stats = state['stats']
                keys = ('complete_success', 'stage_success', 'first_failure_code', 'first_failure_step',
                        'peak_flight_attachment_m', 'minimum_spacing_m')
                trials.append(dict(trial=trial, env=i, final_step=step,
                                   **{k: float(stats[k][i, 0]) for k in keys}))
            done |= just_done
            if done.all() or step == env.max_episode_length:
                break
            state['agents', 'action'] = env.action_spec.zero()
            state = env.step(state)['next']
        if not done.all():
            raise RuntimeError('A measurement environment did not formally terminate')
    return traces, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--runs', type=int, default=2)
    parser.add_argument('--speed', choices=('conservative', 'fast'), default='fast')
    parser.add_argument('--turn', type=float, default=1.)
    args = parser.parse_args()
    cfg = evaluation_config(1, False, 'NetForestRandomLoaded',
                            task_overrides=[f'task.forest.speed={args.speed}'])
    conditions = [(float(scale), turn) for scale in cfg.task.random_forest.measurement_scales
                  for turn in (0., args.turn)]
    cfg.task.env.num_envs = len(conditions)
    # Measure physics independently of the eventual passage speed target.
    cfg.task.assessment.minimum_fast_mean_m_s = 0.0
    plans = [measurement_route(cfg.task, scale, turn) for scale, turn in conditions]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))
    app = init_simulation_app(cfg)
    try:
        from omni.isaac.version import get_version
        from omni_drones.envs.transport.net_forest import NetForestLoaded

        class ForestMeasurement(NetForestLoaded):
            @staticmethod
            def _spawn_obstacles(stage, root, layout):
                pass

        env = ForestMeasurement(cfg, True, layouts=[layout for layout, _ in plans],
                                routes=[route for _, route in plans]).eval()
        env.enable_render(False)
        env.set_seed(20261208)
        samples, trials = measure(env, args.runs)
        save_csv(args.output/'samples.csv', samples)
        save_csv(args.output/'trials.csv', trials)
        save_json(args.output/'conditions.json', {'isaac_sim': get_version()[0], 'conditions': [
            dict(env=i, scale=scale, turn=turn) for i, (scale, turn) in enumerate(conditions)
        ]})
        print(f'Measured {len(trials)} open-space flights and {len(samples)} samples', flush=True)
    finally:
        app.close()


if __name__ == '__main__':
    main()
