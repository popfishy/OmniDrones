"""Evaluate a frozen NetGate policy on a fixed, reproducible set of starts."""

import argparse
import csv
import hashlib
import json
import traceback
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict
from torchrl.envs.utils import ExplorationType, set_exploration_type

from omni_drones import init_simulation_app

ROOT = Path(__file__).resolve().parents[1]
OUTCOMES = ("full_pass", "contact", "invalid_crossing", "unstable", "timeout")


def scenarios(suite, count, first_seed=None):
    # These seeds are reserved for these two suites. Training uses its own seed.
    if first_seed is None:
        first_seed = {"development": 31000, "holdout": 41000}[suite]
    for seed in range(first_seed, first_seed + count):
        unit = torch.rand(2, generator=torch.Generator().manual_seed(seed)).tolist()
        yield seed, (unit[0] * 2 - 1, unit[1] * 2 - 1)


def evaluation_config(batch, video, task="NetGate", straight=False, task_overrides=()):
    course = task != "NetGate"
    with initialize_config_dir(config_dir=str(ROOT / "cfg"), version_base=None):
        cfg = compose(
            config_name="train",
            overrides=[
                f"task={task}",
                "algo=mappo_net_gate",
                f"task.env.num_envs={batch}",
                "headless=true",
                f"record_video={str(video).lower()}",
                "viewer.eye=[12,-29,20]" if course else "viewer.eye=[7,-10,7]",
                "viewer.lookat=[4,0,1.5]" if course else "viewer.lookat=[-0.7,0,2.5]",
                (
                    "viewer.resolution=[960,544]"
                    if task == "NetGateLoading" or "Formation" in task or "Trajectory" in task
                    else "viewer.resolution=[960,540]"
                ),
                *task_overrides,
            ],
        )
    if video:
        with open_dict(cfg.task.sim):
            cfg.task.sim.enable_scene_query_support = True
    if straight and course:
        cfg.task.lateral_reference_gain = 0
    return cfg


@torch.inference_mode()
def evaluate(env, policy, starts, video_path=None, trace=None):
    import imageio.v2 as imageio

    env.fixed_starts = torch.tensor(starts, dtype=torch.float32, device=env.device)
    tracking = "position_rmse_m" in env.observation_spec["stats"]
    video_stride = 4 if tracking else 2
    env.enable_render(video_path is not None)
    if video_path:
        env.sim.render()
        env.sim.render()
    state = env.reset()
    if tracking and env.generated and not env.finite.all():
        raise RuntimeError("Non-finite initial PhysX state before maneuver rollout")
    first_step = torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)
    first_result = torch.zeros_like(first_step)
    passed_gates = torch.zeros_like(first_step)
    failed_gate = torch.zeros_like(first_step)
    extra_stats = {}
    formation = "formation_success" in state["stats"]
    loading = "released" in state["stats"]
    if formation or loading or tracking:
        extra_stats = {
            key: torch.zeros(env.num_envs, device=env.device)
            for key in env._extra_stats
            if key not in ("passed_gates", "failed_gate", "gate_1", "gate_2", "gate_3")
        }
    writer = imageio.get_writer(video_path, fps=1 / (video_stride * env.dt)) if video_path else None
    if writer is not None:
        env.enable_render(False)
    if tracking and trace is not None:
        from net_gate_video import trajectory_sample

        trace.append(trajectory_sample(env))
    if writer is not None:
        from net_gate_video import annotate_formation, annotate_loading, annotate_trajectory, follow_net_camera

        def write_frame(step, refresh=False):
            follow_net_camera(env)
            env.group.update_visual_grid(env.debug_draw)
            env.sim.render()
            if refresh:
                env.sim.render()
            frame = env.render("rgb_array").copy()
            if formation:
                frame = annotate_formation(frame, env, step)
            if loading:
                frame = annotate_loading(frame, env, step)
            if tracking:
                frame = annotate_trajectory(frame, env, trace)
            writer.append_data(frame)
    try:
        if writer is not None:
            write_frame(0, refresh=True)
        with set_exploration_type(ExplorationType.MODE):
            for step in range(1, env.max_episode_length + 1):
                if policy is None:
                    state["agents", "action"] = env.action_spec.zero()
                else:
                    policy.actor(state)
                state = env.step(state)["next"]
                stats = state["stats"]
                if step == 1 and tracking and env.generated and not env.finite.all():
                    raise RuntimeError("Non-finite initial PhysX state before maneuver rollout")
                current_results = torch.cat(
                    [stats[key] for key in ("stage_success", *OUTCOMES[1:])], dim=1
                ).bool()
                done = state["done"].squeeze(1) & (first_step == 0)
                if not (current_results[done].sum(1) == 1).all():
                    raise RuntimeError("Each completed episode must have exactly one outcome")
                first_result[done] = current_results[done].long().argmax(1)
                first_step[done] = step
                if "passed_gates" in stats:
                    passed_gates[done] = stats["passed_gates"][done, 0].long()
                    failed_gate[done] = stats["failed_gate"][done, 0].long()
                for key, storage in extra_stats.items():
                    storage[done] = stats[key][done, 0]
                finished = bool((first_step > 0).all())
                if tracking and trace is not None:
                    trace.append(trajectory_sample(env))
                if writer is not None and (step % video_stride == 0 or finished):
                    write_frame(step)
                if finished:
                    break
    finally:
        if writer is not None:
            writer.close()
    if (first_step == 0).any():
        raise RuntimeError("One or more episodes have no terminal result")
    rows = [
        (OUTCOMES[result], step, passed, failed)
        for result, step, passed, failed in zip(
            first_result.tolist(), first_step.tolist(), passed_gates.tolist(), failed_gate.tolist()
        )
    ]
    metrics = [dict() for _ in rows]
    for key, storage in extra_stats.items():
        for record, value in zip(metrics, storage.tolist()):
            record[key] = value
    return rows, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="path, zero, straight-zero, or legacy-zero")
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=("development", "holdout"), default="holdout")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--video-seed", type=int)
    parser.add_argument("--trace", action="store_true", help="record each physics step of a single trajectory episode")
    parser.add_argument("--task", default="NetGate")
    parser.add_argument("--first-seed", type=int)
    parser.add_argument("--task-override", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--formation-mode", choices=("adaptive", "expanded", "compressed"))
    args = parser.parse_args()
    if args.episodes <= 0 or args.batch <= 0:
        parser.error("episodes and batch must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = args.checkpoint in {"zero", "straight-zero", "legacy-zero"}
    checkpoint = None if baseline else Path(args.checkpoint).resolve(strict=True)
    checkpoint_hash = None if baseline else hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    probe = list(scenarios(args.suite, args.episodes, args.first_seed))
    if args.video_seed is not None:
        probe = [scenario for scenario in probe if scenario[0] == args.video_seed]
        if not probe:
            parser.error("video seed is outside the chosen suite")
        args.batch = 1
    if args.trace and (len(probe) != 1 or "Trajectory" not in args.task):
        parser.error("--trace requires a single trajectory episode")
    cfg = evaluation_config(
        args.batch,
        args.video_seed is not None,
        args.task,
        straight=args.checkpoint == "straight-zero",
        task_overrides=[f"task.{item}" for item in args.task_override],
    )
    if args.formation_mode:
        if "formation_mode" not in cfg.task:
            parser.error("--formation-mode requires a formation task")
        cfg.task.formation_mode = args.formation_mode
    if args.checkpoint == "legacy-zero":
        if "trajectory" not in cfg.task:
            parser.error("legacy-zero requires a trajectory task")
        cfg.task.trajectory.guidance = "legacy"
    state = {} if baseline else torch.load(checkpoint, map_location="cpu")
    app = init_simulation_app(cfg)
    try:
        from omni.isaac.version import get_version
        from omni_drones.envs.isaac_env import IsaacEnv
        from omni_drones.learning.ppo.mappo import MAPPO

        # Seed before cloning and the first PhysX initialization as well as before resets.
        torch.manual_seed(probe[0][0])
        env = IsaacEnv.REGISTRY[cfg.task.name](cfg, headless=True).eval()
        policy = None
        if not baseline:
            policy = MAPPO(
                cfg.algo, env.observation_spec, env.action_spec, env.reward_spec, env.device
            )
            policy.load_state_dict(state)
            policy.actor.eval().requires_grad_(False)
        env.set_seed(probe[0][0])
        task = cfg.task
        records = []
        trace = [] if args.trace or (args.video_seed is not None and "trajectory" in task) else None
        for batch_start in range(0, len(probe), args.batch):
            batch = probe[batch_start : batch_start + args.batch]
            first_gate_y = task.gates[0][1] if "gates" in task else 0
            starts = [
                (task.start_x + x * task.start_x_jitter, first_gate_y + y * task.start_y_jitter)
                for _, (x, y) in batch
            ]
            video_path = (
                args.output / f"episode_{args.video_seed}.mp4"
                if args.video_seed is not None
                else None
            )
            outcomes, metrics = evaluate(
                env, policy, starts + [starts[-1]] * (args.batch - len(batch)), video_path, trace
            )
            for (seed, _), (x, y), (reason, steps, passed, failed), measurements in zip(
                batch, starts, outcomes, metrics
            ):
                records.append(
                    {
                        "seed": seed,
                        "start_x_m": x,
                        "start_y_m": y,
                        "outcome": reason,
                        "physics_steps": steps,
                        "checkpoint_sha256": checkpoint_hash,
                    }
                )
                if "gates" in task:
                    records[-1].update(passed_gates=passed, failed_gate=failed)
                if measurements:
                    records[-1].update(measurements)
                if "first_failure_code" in measurements:
                    code = int(measurements["first_failure_code"])
                    recorded_step = int(measurements["first_failure_step"])
                    if code and (reason == "full_pass" or recorded_step < steps):
                        first_failure = env.metric_failures[code - 1]
                    else:
                        first_failure = "" if reason == "full_pass" else reason
                        records[-1]["first_failure_step"] = steps if first_failure else 0
                        if reason == "unstable" and measurements.get("assembly_ceiling_peak_m", 0.0) > 8.0:
                            first_failure = "assembly_above_8m_ceiling"
                    records[-1]["first_failure_reason"] = first_failure
                elif "complete_success" in measurements:
                    records[-1]["first_failure_reason"] = (
                        reason
                        if reason != "full_pass"
                        else "formation" if not measurements["complete_success"] else ""
                    )
                    for index, width in enumerate(task.gate_widths, 1):
                        records[-1][f"gate_{index}_opening"] = width
                        records[-1][f"gate_{index}_passed"] = int(passed >= index)
                if "released" in measurements:
                    failure = next(
                        (
                            key
                            for key in (
                                "premature_release",
                                "slow",
                                "missed",
                                "dropped",
                                "unsettled",
                            )
                            if measurements[key]
                        ),
                        reason,
                    )
                    records[-1]["first_failure_reason"] = (
                        ""
                        if reason == "full_pass"
                        else reason if reason in ("contact", "invalid_crossing") else failure
                    )
            print(f"Evaluated {len(records)}/{len(probe)}", flush=True)
        output_name = f"video_{args.video_seed}" if args.video_seed is not None else args.suite
        with (args.output / f"{output_name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        if trace:
            with (args.output / f"{output_name}_trace.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(trace[0]))
                writer.writeheader()
                writer.writerows(trace)
        counts = {
            outcome: sum(row["outcome"] == outcome for row in records) for outcome in OUTCOMES
        }
        summary = {
            "suite": args.suite,
            "episodes": len(records),
            "checkpoint": args.checkpoint if baseline else checkpoint.name,
            "checkpoint_sha256": checkpoint_hash,
            "training_frames": state.get("_training_frames"),
            "counts": counts,
            "other_not_passed": sum(counts[key] for key in OUTCOMES[2:]),
            "isaac_sim": get_version()[0],
            "isaac_sim_build": get_version()[-1],
        }
        if "gates" in task:
            summary["task"] = args.task
            summary["gate_passes"] = [
                sum(row["passed_gates"] >= i for row in records)
                for i in range(1, len(task.gates) + 1)
            ]
        if "first_failure_code" in records[0]:
            summary["complete_successes"] = sum(int(row["complete_success"]) for row in records)
            summary["assessment"] = OmegaConf.to_container(task.trajectory.assessment)
            summary["assessment"].update(start_s=env.assessment_start, end_s=env.assessment_end)
            if "vertical_assessment" in task.trajectory:
                summary["vertical_assessment"] = OmegaConf.to_container(task.trajectory.vertical_assessment)
            summary["preinstalled_payload_kg"] = float(task.payload_mass)
            summary["payload_installation"] = "fixed_at_reset" if task.payload_mass else "empty"
            summary["telemetry_period_s"] = env.dt
            summary["velocity_filter_time_constant_s"] = float(task.trajectory.measurement_filter_s)
            diagnostics = env.reference.diagnostics()
            if env.generated:
                import numpy as np

                diagnostics["nominal_side_clearance_m"] = env.reference_gate_clearance
                times = np.arange(env.reference_final_step + 1) * env.dt
                times[-1] = env.reference.times[-1]
                columns = ["time_s"] + [
                    f"{quantity}_{axis}_{unit}" for quantity, unit in (("p", "m"), ("v", "m_s"), ("a", "m_s2"))
                    for axis in "xyz"
                ]
                center_reference = env.reference.sample(times)
                samples = np.column_stack((times, center_reference.reshape(-1, 9)))
                if hasattr(env, "vertical_metrics"):
                    columns += ["roll_ref_deg", "pitch_ref_deg", "yaw_ref_deg"]
                    for reference_kind in ("offset", "nominal"):
                        columns += [f"drone_{agent}_{reference_kind}_{quantity}_{axis}_{unit}"
                                    for quantity, unit in (("p", "m"), ("v", "m_s"), ("a", "m_s2"))
                                    for agent in range(1, 5) for axis in "xyz"]
                    offsets = env.reference.formation(times, env.formation[0].cpu().numpy(),
                                                      task.trajectory.compressed_scale)
                    absolute = center_reference[:, :, None, :] + offsets
                    absolute[:, 0, :, 2] += float(env.nominal_drone_height_offset[0])
                    diagnostics["nominal_drone_height_offset_m"] = float(env.nominal_drone_height_offset[0])
                    samples = np.column_stack((samples, np.rad2deg(env.reference.attitude(times)),
                                               offsets.reshape(-1, 36), absolute.reshape(-1, 36)))
                np.savetxt(args.output / "reference.csv", samples, delimiter=",", header=",".join(columns), comments="")
            (args.output / "trajectory.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
        elif "complete_success" in records[0]:
            summary["complete_successes"] = sum(int(row["complete_success"]) for row in records)
            summary["formation_passes"] = [
                sum(int(row[f"gate_{i}_formation"]) for row in records) for i in range(1, 4)
            ]
            summary["mean_full_pass_steps"] = (
                sum(row["physics_steps"] for row in records if row["outcome"] == "full_pass")
                / counts["full_pass"]
                if counts["full_pass"]
                else None
            )
        if "released" in records[0]:
            summary["loading_stages"] = {
                key: sum(int(row[key]) for row in records)
                for key in ("released", "loaded", "retained", "settled")
            }
        OmegaConf.save(cfg, args.output / f"{output_name}_config.yaml", resolve=True)
        (args.output / f"{output_name}.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
