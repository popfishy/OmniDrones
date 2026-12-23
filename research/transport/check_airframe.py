"""Exercise the same incremental loops on an untethered Isaac UAV."""

import argparse
from pathlib import Path
import traceback

import numpy as np
import torch

from research.common.runtime import evaluation_config, write
from omni_drones import init_simulation_app


def check(cfg):
    from omni.usd import get_context
    from pxr import UsdPhysics
    from omni_drones.controllers.net_indi import DualLoopINDI
    from omni_drones.envs.single.hover import Hover
    from omni_drones.envs.transport.differential_airframe import calibrate_airframe
    from omni_drones.utils.torch import quat_rotate

    env = Hover(cfg, headless=True)
    env.enable_render(False)
    drone = env.drone
    drone.integrate_rotor_force = True
    drone.record_rotor_moments = True
    env.controller = env.controller.to(env.device)
    template = drone.get_state()[..., :3].clone()
    env.load_acceleration = torch.zeros_like(template)
    calibrate_airframe(env)
    inertia = template.new_tensor([drone.params['inertia'][key] for key in ('xx', 'yy', 'zz')]).diag()
    allocation = torch.block_diag(inertia, template.new_tensor([[1.]])) @ torch.linalg.inv(env.controller.mixer)
    gravity = -template.new_tensor(cfg.sim.gravity)
    loop = DualLoopINDI(template, env.controller.mass, inertia, allocation, env.controller.max_thrusts,
                        gravity, .008, torch.zeros_like(template), 5., 4.7,
                        template.new_tensor([70., 70., 18.]), template.new_tensor([16., 16., 7.]), response=.65)
    stage = get_context().get_stage()
    for base_path in drone.base_link.prim_paths:
        for joint in stage.GetPrimAtPath(base_path).GetChildren():
            if joint.GetName().startswith('rotor_') and joint.IsA(UsdPhysics.RevoluteJoint):
                drive = UsdPhysics.DriveAPI.Get(joint, 'angular')
                if drive:
                    drive.CreateDampingAttr(0.)
                    drive.CreateStiffnessAttr(0.)
    ids = torch.arange(len(template), device=env.device)
    drone._reset_idx(ids)
    attitude = template.new_tensor([1., 0., 0., 0.]).expand(*template.shape[:-1], 4)
    drone.set_world_poses(env.init_poses[0], attitude, ids)
    drone.set_joint_velocities(torch.zeros_like(drone.get_joint_velocities()), env_indices=ids)
    drone.set_velocities(torch.zeros_like(env.init_vels), ids)
    env.sim.physics_sim_view.update_articulations_kinematic()
    origin = drone.get_state()[..., :3].clone()
    com = drone.base_link.get_coms()[0].reshape_as(template).to(env.device)
    offset = template.new_tensor([.12, -.08, .12])
    disturbance = template.new_tensor([.75, .0, -1.1]).expand_as(template)
    moment = template.new_tensor([.012, -.009, 0.]).expand_as(template)
    dt, steps = cfg.sim.dt, round(.008 / cfg.sim.dt)
    for coefficient in (drone.tau_up, drone.tau_down):
        coefficient.copy_(1 - (1 - coefficient).pow(1 / steps))
    history = []
    for tick in range(1000):
        position, rotation, velocity, omega = drone.get_state()[..., :13].split((3, 4, 3, 3), -1)
        velocity = velocity - torch.linalg.cross(omega, quat_rotate(rotation, com))
        frame = loop.observe(rotation, velocity, omega)
        target = origin + (offset if tick >= 250 else 0.)
        action = loop.command(frame, target - position, -velocity, torch.zeros_like(template), template[..., :1] * 0)
        history.append([float((position - target).norm(dim=-1).max()), float(loop.force_bias[0, 0, 2] * env.controller.mass),
                        float(-loop.moment_bias[0, 0, 0]), float(loop.saturated.any())])
        for _ in range(steps):
            drone.get_state()
            drone.apply_action(action)
            thrust = drone.thrusts[..., 2]
            loop.record(drone.up * thrust.sum(-1, keepdim=True), thrust @ allocation[:3].T)
            if 500 <= tick < 750:
                drone.base_link.apply_forces_and_torques_at_pos(disturbance.reshape(-1, 3), moment.reshape(-1, 3), is_global=True)
            env.sim.step(False)
    stats = np.asarray(history)
    torch.testing.assert_close(loop.allocation[2], (-drone.directions * drone.KM / drone.KF)[0, 0], atol=1e-7, rtol=1e-5)
    report = dict(dt_ms=dt * 1000, control_ms=8, hover_rms_m=float(np.sqrt(np.mean(stats[150:250, 0]**2))),
                  recovered_rms_m=float(np.sqrt(np.mean(stats[-100:, 0]**2))),
                  disturbed_rms_m=float(np.sqrt(np.mean(stats[650:750, 0]**2))),
                  applied_vertical_n=-1.1, estimated_vertical_n=float(stats[650:750, 1].mean()),
                  applied_moment_x_nm=.012, estimated_moment_x_nm=float(stats[650:750, 2].mean()),
                  saturated_s=float(stats[:, 3].sum() * .008), finite=bool(np.isfinite(stats).all()))
    report['pass'] = (report['finite'] and report['hover_rms_m'] < .1 and report['recovered_rms_m'] < .1
                      and abs(report['estimated_vertical_n'] - 1.1) < .2
                      and abs(report['estimated_moment_x_nm'] - .012) < .006)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose an unused output path')
    cfg = evaluation_config(1, False, 'Hover', task_overrides=['task.drone_model.name=DifferentialUAV', 'task.sim.dt=0.002'])
    app = init_simulation_app(cfg)
    try:
        result = check(cfg)
        write(args.output, result)
        print('COMPLETE', result, flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()
