"""Progressive GPU/RTX verification for the experimental NetCapture tree.

Examples:
    python scripts/test/test_net_capture_cloth_scene.py --resets 100 --steps 600 --no-video
    python scripts/test/test_net_capture_cloth_scene.py --envs 4 --resets 3 --steps 150
    python scripts/test/test_net_capture_cloth_scene.py --resets 100 --steps 625 --no-video --lee-hover --assert-equilibrium
    python scripts/test/test_net_capture_cloth_scene.py --steps 625 --no-video --lee-hover --preloaded --assert-loaded
"""

import argparse
import glob
import os
import sys
import time


parser = argparse.ArgumentParser()
parser.add_argument("--envs", type=int, default=1)
parser.add_argument("--resets", type=int, default=3)
parser.add_argument("--steps", type=int, default=150)
parser.add_argument("--no-video", action="store_true")
parser.add_argument("--gui", action="store_true")
parser.add_argument("--attachment-limit", type=float, default=0.25)
parser.add_argument("--virtual-edge-limit", type=float, default=0.40)
parser.add_argument("--disable-virtual", action="store_true")
parser.add_argument("--enable-node-collision", action="store_true")
parser.add_argument("--enable-ground-collision", action="store_true")
parser.add_argument("--attachment-stiffness", type=float)
parser.add_argument("--attachment-damping", type=float)
parser.add_argument("--attachment-max-force", type=float)
parser.add_argument("--virtual-stiffness", type=float)
parser.add_argument("--virtual-damping", type=float)
parser.add_argument("--virtual-max-force", type=float)
parser.add_argument("--physics-dt", type=float)
parser.add_argument("--substeps", type=int)
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--height", type=int, default=540)
parser.add_argument("--replicate-physics", action="store_true")
parser.add_argument("--use-flatcache", action="store_true")
parser.add_argument("--disable-net-visual", action="store_true")
parser.add_argument("--allow-root-sync-warning", action="store_true")
parser.add_argument("--no-auto-reset", action="store_true")
parser.add_argument("--skip-log-check", action="store_true")
parser.add_argument(
    "--rotor-action",
    type=float,
    default=None,
    help="Apply one constant command to all rotors during the physics sweep.",
)
parser.add_argument(
    "--lee-hover",
    action="store_true",
    help="Use Lee hold control with the environment's suspended-load feed-forward.",
)
parser.add_argument("--lee-z-offset", type=float, default=0.0)
parser.add_argument("--assert-equilibrium", action="store_true")
parser.add_argument("--net-drift-limit", type=float, default=0.15)
parser.add_argument("--net-speed-limit", type=float, default=0.10)
parser.add_argument("--preloaded", action="store_true")
parser.add_argument("--assert-loaded", action="store_true")
parser.add_argument("--loaded-relative-speed-limit", type=float, default=0.20)
args = parser.parse_args()
sys.argv = [sys.argv[0]]
test_started_at = time.time()

if args.gui:
    import ctypes

    ctypes.CDLL("libX11.so.6").XInitThreads()

from omegaconf import OmegaConf
from omni_drones import init_simulation_app


bootstrap_cfg = OmegaConf.create(
    {
        "headless": not args.gui,
        "record_video": not args.no_video,
        "sim": {"device": "cuda:0"},
        "viewer": {"resolution": [args.width, args.height]},
    }
)
simulation_app = init_simulation_app(bootstrap_cfg)

import imageio
import torch

from omni_drones.envs.net_capture import NetCaptureCloth


project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
task_cfg = OmegaConf.load(
    os.path.join(project_root, "cfg/task/NetCapture/NetCaptureCloth.yaml")
)
base_env = OmegaConf.load(os.path.join(project_root, "cfg/base/env_base.yaml"))
base_sim = OmegaConf.load(os.path.join(project_root, "cfg/base/sim_base.yaml"))
task_cfg = OmegaConf.merge(base_env, base_sim, task_cfg)
task_cfg.env.num_envs = args.envs
if args.preloaded or args.assert_loaded:
    task_cfg.curriculum.manual_stage = 1
    task_cfg.curriculum.stages[1].captured_mix_probability = 1.0
if args.enable_node_collision:
    task_cfg.tree.node_collision = True
if args.enable_ground_collision:
    task_cfg.tree.ground_collision = True
for arg_name, cfg_name in (
    ("attachment_stiffness", "attachment_stiffness"),
    ("attachment_damping", "attachment_damping"),
    ("attachment_max_force", "attachment_max_force"),
    ("virtual_stiffness", "virtual_edge_stiffness"),
    ("virtual_damping", "virtual_edge_damping"),
    ("virtual_max_force", "virtual_edge_max_force"),
):
    value = getattr(args, arg_name)
    if value is not None:
        task_cfg.tree[cfg_name] = value
if args.physics_dt is not None:
    task_cfg.sim.dt = args.physics_dt
if args.substeps is not None:
    task_cfg.sim.substeps = args.substeps
if args.replicate_physics:
    task_cfg.sim.replicate_physics = True
if args.use_flatcache:
    task_cfg.sim.use_flatcache = True

cfg = OmegaConf.create(
    {
        "task": task_cfg,
        "sim": task_cfg.sim,
        "env": task_cfg.env,
        "headless": not args.gui,
        "record_video": not args.no_video,
        "viewer": {
            "eye": [8.0, 0.0, 6.0],
            "lookat": [0.0, 0.0, 3.0],
            "resolution": [args.width, args.height],
        },
    }
)

print(f"Creating NetCaptureCloth ({args.envs} envs)...")
print(
    "coupling: "
    f"attachment=(k={task_cfg.tree.attachment_stiffness}, "
    f"d={task_cfg.tree.attachment_damping}, "
    f"max={task_cfg.tree.attachment_max_force}), "
    f"virtual=(k={task_cfg.tree.virtual_edge_stiffness}, "
    f"d={task_cfg.tree.virtual_edge_damping}, "
    f"max={task_cfg.tree.virtual_edge_max_force}); "
    f"physics_dt={task_cfg.sim.dt}, substeps={task_cfg.sim.substeps}"
)
env = NetCaptureCloth(cfg, headless=not args.gui)
print(
    f"articulations={env.group._view.count}, nodes={env.group.net_nodes_view.count}, "
    f"physical_edges_per_env={env.group.num_physical_edges}, "
    f"virtual_edges_per_env={env.group.num_virtual_edges}"
)
initial_nodes, _ = env.group.net_nodes_view.get_world_poses(clone=True)
initial_roots, _ = env.group.get_world_poses(clone=True)
initial_joints = env.group.get_joint_positions(clone=True)
print(
    "initial: "
    f"nodes_finite={bool(torch.isfinite(initial_nodes).all())}, "
    f"node_range=[{initial_nodes.amin().item():.4f}, {initial_nodes.amax().item():.4f}], "
    f"root_range=[{initial_roots.amin().item():.4f}, {initial_roots.amax().item():.4f}], "
    f"joint_range=[{initial_joints.amin().item():.4f}, {initial_joints.amax().item():.4f}], "
    f"attachment_max={env.get_attachment_errors().amax().item():.5f}m, "
    f"virtual_edge_max={env.get_virtual_edge_errors().amax().item():.5f}m"
)


def assert_finite_state(label):
    node_pos, _ = env.group.net_nodes_view.get_world_poses(clone=False)
    node_vel = env.group.net_nodes_view.get_velocities(clone=False)
    rope_pos, _ = env.group.rope_segs_view.get_world_poses(clone=False)
    rope_vel = env.group.rope_segs_view.get_velocities(clone=False)
    root_pos, _ = env.group.get_world_poses(clone=False)
    root_vel = env.group.get_velocities(clone=False)
    drone_state = env.drone.get_state()
    tensors = {
        "net positions": node_pos,
        "net velocities": node_vel,
        "rope positions": rope_pos,
        "rope velocities": rope_vel,
        "tether roots": root_pos,
        "tether root velocities": root_vel,
        "drone state": drone_state,
    }
    non_finite = [
        name for name, tensor in tensors.items() if not torch.isfinite(tensor).all()
    ]
    if non_finite:
        raise RuntimeError(f"Non-finite {label} state: {non_finite}")
    return node_pos


max_attachment_error = 0.0
max_virtual_edge_error = 0.0
for reset_index in range(args.resets):
    env.reset()
    assert_finite_state(f"reset {reset_index + 1}")
    errors = env.get_attachment_errors()
    virtual_errors = env.get_virtual_edge_errors()
    if not torch.isfinite(errors).all():
        raise RuntimeError(f"Non-finite attachment residual after reset {reset_index}: {errors}")
    if not torch.isfinite(virtual_errors).all():
        raise RuntimeError(
            f"Non-finite virtual-edge residual after reset {reset_index}: {virtual_errors}"
        )
    reset_max = errors.max().item()
    virtual_max = virtual_errors.max().item()
    max_attachment_error = max(max_attachment_error, reset_max)
    max_virtual_edge_error = max(max_virtual_edge_error, virtual_max)
    if reset_index == 0 or (reset_index + 1) % 10 == 0 or reset_index == args.resets - 1:
        print(
            f"reset {reset_index + 1:03d}: attachment_max={reset_max:.5f}m, "
            f"virtual_edge_max={virtual_max:.5f}m"
        )

capture_video = not args.no_video
constant_actions = None
if args.rotor_action is not None:
    constant_actions = torch.full(
        (args.envs, env.drone.n, env.drone.action_spec.shape[-1]),
        args.rotor_action,
        device=env.device,
    )
if args.lee_hover:
    env.controller = env.controller.to(env.device)
    lee_target_pos = env.drone.get_state()[..., :3].clone()
    lee_target_pos[..., 2] += args.lee_z_offset
    equilibrium_nodes, _ = env.group.net_nodes_view.get_world_poses(clone=True)
    equilibrium_centre = equilibrium_nodes.mean(dim=1)
    maximum_net_drift = 0.0
    maximum_net_speed = 0.0
video_writer = None
out_path = None
if capture_video:
    out_dir = os.path.join(os.path.dirname(__file__), "_outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"test_netcapture_tree_{args.envs}envs.mp4")
    video_writer = imageio.get_writer(out_path, fps=30, codec="libx264")

try:
    rollout_resets = 0
    for step in range(args.steps):
        node_pos = None
        step_max = 0.0
        virtual_max = 0.0
        for substep in range(env.substeps):
            if args.lee_hover:
                root_state = env.drone.get_state()[..., :13]
                rotor_commands = env.controller.compute(
                    root_state,
                    target_pos=lee_target_pos,
                    target_vel=torch.zeros_like(root_state[..., :3]),
                    target_acc=env._load_feedforward_acceleration(),
                    target_yaw=torch.zeros_like(root_state[..., :1]),
                )
                env.drone.apply_action(rotor_commands)
            elif constant_actions is not None:
                env.drone.apply_action(constant_actions)
            node_forces, target_forces = env._compute_capture_proxy_forces()
            env.group.apply_net_forces(
                include_virtual_edges=not args.disable_virtual,
                external_node_forces=node_forces,
            )
            env.target.apply_forces(target_forces, is_global=True)
            render_substep = (
                args.gui and not capture_video and substep == env.substeps - 1
            )
            env.sim.step(render=render_substep)
            node_pos = assert_finite_state(f"step {step}, substep {substep}")
            errors = env.get_attachment_errors()
            virtual_errors = env.get_virtual_edge_errors()
            substep_attachment_max = errors.max().item()
            substep_virtual_max = virtual_errors.max().item()
            step_max = max(step_max, substep_attachment_max)
            virtual_max = max(virtual_max, substep_virtual_max)
            max_attachment_error = max(
                max_attachment_error, substep_attachment_max
            )
            max_virtual_edge_error = max(
                max_virtual_edge_error, substep_virtual_max
            )
            if args.lee_hover:
                node_velocity = env.group.net_nodes_view.get_velocities(
                    clone=False
                )[..., :3]
                net_centre = node_pos.mean(dim=1)
                net_centre_speed = torch.linalg.vector_norm(
                    node_velocity.mean(dim=1), dim=-1
                )
                maximum_net_drift = max(
                    maximum_net_drift,
                    torch.linalg.vector_norm(
                        net_centre - equilibrium_centre, dim=-1
                    ).max().item(),
                )
                maximum_net_speed = max(
                    maximum_net_speed, net_centre_speed.max().item()
                )
        if capture_video:
            if not args.disable_net_visual:
                env.group.update_visual_grid(env.debug_draw)
            env.sim.render()
            video_writer.append_data(env.render(mode="rgb_array").copy())
        if step % 30 == 0 or step == args.steps - 1:
            drone_state = env.drone.get_state()
            print(
                f"step {step:04d}: attachment_max={step_max:.5f}m, "
                f"virtual_edge_max={virtual_max:.5f}m, "
                f"net_z=[{node_pos[..., 2].min().item():.3f}, "
                f"{node_pos[..., 2].max().item():.3f}], "
                f"drone_z=[{drone_state[..., 2].min().item():.3f}, "
                f"{drone_state[..., 2].max().item():.3f}]"
            )
        if not args.no_auto_reset:
            drone_state = env.drone.get_state()
            if (drone_state[..., 2] < 0.2).any():
                env.reset()
                assert_finite_state(f"rollout reset after step {step}")
                rollout_resets += 1
finally:
    if video_writer is not None:
        video_writer.close()

if out_path is not None:
    print(f"Video saved to: {out_path}")

print(f"maximum attachment residual: {max_attachment_error:.5f}m")
print(f"maximum virtual-edge residual: {max_virtual_edge_error:.5f}m")
print(f"automatic rollout resets: {rollout_resets}")
if args.lee_hover:
    print(f"maximum equilibrium net drift: {maximum_net_drift:.5f}m")
    print(f"maximum equilibrium net speed: {maximum_net_speed:.5f}m/s")
    if args.assert_equilibrium:
        if maximum_net_drift >= args.net_drift_limit:
            raise SystemExit(
                "FAIL: equilibrium net drift "
                f"{maximum_net_drift:.5f} >= {args.net_drift_limit:.5f}m"
            )
        if maximum_net_speed >= args.net_speed_limit:
            raise SystemExit(
                "FAIL: equilibrium net speed "
                f"{maximum_net_speed:.5f} >= {args.net_speed_limit:.5f}m/s"
            )
if args.preloaded or args.assert_loaded:
    target_velocity = env.target.get_velocities(clone=False)[..., :3]
    node_velocity = env.group.net_nodes_view.get_velocities(clone=False)[..., :3]
    loaded_relative_speed = torch.linalg.vector_norm(
        target_velocity - node_velocity.mean(dim=1), dim=-1
    ).max().item()
    print(f"preloaded target relative speed: {loaded_relative_speed:.5f}m/s")
    if args.assert_loaded and loaded_relative_speed >= args.loaded_relative_speed_limit:
        raise SystemExit(
            "FAIL: preloaded relative speed "
            f"{loaded_relative_speed:.5f} >= "
            f"{args.loaded_relative_speed_limit:.5f}m/s"
        )
env.close()

if not args.skip_log_check:
    log_glob = os.path.expanduser(
        "~/.local/share/ov/pkg/isaac-sim-4.1.0/kit/logs/Kit/*/4.1/kit_*.log"
    )
    candidate_logs = [
        path
        for path in glob.glob(log_glob)
        if os.path.getmtime(path) >= test_started_at - 2.0
    ]
    if candidate_logs:
        latest_log = max(candidate_logs, key=os.path.getmtime)
        with open(latest_log, "r", encoding="utf-8", errors="replace") as log_file:
            log_text = log_file.read()
        root_sync_message = (
            "PxArticulationLink::setGlobalPose(): it is illegal to call this method "
            "if PxSceneFlag::eENABLE_DIRECT_GPU_API is enabled!"
        )
        root_sync_warning_count = log_text.count(root_sync_message)
        checked_log_text = log_text
        if args.allow_root_sync_warning:
            expected_root_sync_warnings = args.envs * 5
            if root_sync_warning_count > expected_root_sync_warnings:
                raise SystemExit(
                    "FAIL: rendered articulation-root synchronization messages "
                    f"repeated {root_sync_warning_count} times; expected at most "
                    f"{expected_root_sync_warnings}"
                )
            checked_log_text = checked_log_text.replace(root_sync_message, "")
        forbidden_messages = (
            "eENABLE_DIRECT_GPU_API",
            "PxRigidDynamic::setGlobalPose",
            "PxArticulationLink::setGlobalPose",
            "PxRigidBody::setLinearVelocity",
            "PxRigidBody::setAngularVelocity",
            "It is not allowed to add a non-GPU compatible PxConstraint",
            "CUDA error: an illegal instruction",
            "GPU crash is detected",
            "ERROR_DEVICE_LOST",
        )
        found = [
            message for message in forbidden_messages if message in checked_log_text
        ]
        if found:
            raise SystemExit(
                f"FAIL: forbidden GPU/PhysX messages in {latest_log}: {found}"
            )
        print(f"PASS: no forbidden GPU/PhysX messages in {latest_log}")
        if root_sync_warning_count:
            print(
                "WARNING: one-time Direct-GPU articulation-root render sync "
                f"messages: {root_sync_warning_count}"
            )
        root_pose_warning = "PxArticulationReducedCoordinate::setRootGlobalPose pose is not valid"
        root_pose_warning_count = log_text.count(root_pose_warning)
        if root_pose_warning_count:
            print(
                "WARNING: one-time rendered articulation-root synchronization "
                f"messages: {root_pose_warning_count}"
            )
    else:
        raise SystemExit(
            f"FAIL: no Kit log created after test start under {log_glob}"
        )

if max_attachment_error > args.attachment_limit:
    raise SystemExit(
        f"FAIL: attachment residual {max_attachment_error:.5f}m exceeds "
        f"{args.attachment_limit:.5f}m"
    )
if max_virtual_edge_error > args.virtual_edge_limit:
    raise SystemExit(
        f"FAIL: virtual-edge residual {max_virtual_edge_error:.5f}m exceeds "
        f"{args.virtual_edge_limit:.5f}m"
    )
print("PASS: tree state finite and all rope/net constraints remain within limits")
simulation_app.close()
