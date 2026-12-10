import logging
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

if os.environ.get("DISPLAY"):
    import ctypes

    ctypes.CDLL("libX11.so.6").XInitThreads()

import hydra
import torch
import numpy as np
import pandas as pd
import wandb
# import matplotlib.pyplot as plt

from torch.func import vmap
from tqdm import tqdm
from omegaconf import OmegaConf

from omni_drones import init_simulation_app
from torchrl.data import CompositeSpec
from torchrl.envs.utils import set_exploration_type, ExplorationType
from omni_drones.utils.torchrl import SyncDataCollector
from omni_drones.utils.torchrl.transforms import (
    FromMultiDiscreteAction,
    FromDiscreteAction,
    ravel_composite,
    AttitudeController,
    RateController,
)
from omni_drones.utils.wandb import init_wandb
from omni_drones.utils.torchrl import RenderCallback, EpisodeStats
from omni_drones.learning import ALGOS

from setproctitle import setproctitle
from torchrl.envs.transforms import TransformedEnv, InitTracker, Compose


@hydra.main(version_base=None, config_path=".", config_name="train")
def main(cfg):
    # 解析Hydra配置（支持命令行覆盖，如algo=ppo）
    OmegaConf.register_new_resolver("eval", eval)
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    console_cfg = cfg.get("console", {})
    console_level = getattr(
        logging,
        str(console_cfg.get("log_level", "INFO")).upper(),
        logging.INFO,
    )
    logging.getLogger().setLevel(console_level)
    # 初始化Isaac Sim仿真进程（必须先启动，否则环境无法加载）
    simulation_app = init_simulation_app(cfg)
    # SimulationApp and extensions may reconfigure the Python root logger.
    logging.getLogger().setLevel(console_level)
    run = init_wandb(cfg)
    run_dir = run.dir
    os.makedirs(run_dir, exist_ok=True)
    metrics_path = cfg.get("metrics_path")
    if metrics_path:
        metrics_path = Path(metrics_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
    setproctitle(run.name)
    if bool(console_cfg.get("full_config", False)):
        print(OmegaConf.to_yaml(cfg))
    else:
        logging.info(
            "Run: task=%s algo=%s envs=%s total_frames=%s eval_interval=%s "
            "video=%s resolution=%s",
            cfg.task.name,
            cfg.algo.name,
            cfg.task.env.num_envs,
            f"{int(cfg.total_frames):,}",
            cfg.eval_interval,
            cfg.record_video,
            list(cfg.viewer.resolution),
        )

    from omni_drones.envs.isaac_env import IsaacEnv

    env_class = IsaacEnv.REGISTRY[cfg.task.name]
    base_env = env_class(cfg, headless=cfg.headless)
    if bool(console_cfg.get("debug_details", False)):
        logging.info(
            "Environment TensorDict shapes: %s",
            base_env.fake_tensordict().shapes,
        )
        if hasattr(base_env, "drone"):
            logging.info("%s", base_env.drone)

    # 环境变换（TorchRL封装，支持观测展平、动作离散化）
    transforms = [InitTracker()]

    # 展平观测（CompositeSpec → 一维Tensor，适配MLP编码器）
    if cfg.task.get("ravel_obs", False):
        transform = ravel_composite(base_env.observation_spec, ("agents", "observation"))
        transforms.append(transform)
    if cfg.task.get("ravel_obs_central", False):
        transform = ravel_composite(base_env.observation_spec, ("agents", "observation_central"))
        transforms.append(transform)

    # optionally discretize the action space or use a controller
    # 动作离散化（如multidiscrete:5 → 动作空间分为5个离散区间）
    action_transform: str = cfg.task.get("action_transform", None)
    if action_transform is not None:
        if action_transform.startswith("multidiscrete"):
            nbins = int(action_transform.split(":")[1])
            transform = FromMultiDiscreteAction(nbins=nbins)
            transforms.append(transform)
        elif action_transform.startswith("discrete"):
            nbins = int(action_transform.split(":")[1])
            transform = FromDiscreteAction(nbins=nbins)
            transforms.append(transform)
        else:
            raise NotImplementedError(f"Unknown action transform: {action_transform}")

    env = TransformedEnv(base_env, Compose(*transforms)).train()
    env.set_seed(cfg.seed)

    try:
        # 从算法注册表加载策略（如ppo→PPOPolicy，mappo→MAPPOPolicy）
        policy_cls = ALGOS[cfg.algo.name.lower()]
    except KeyError:
        raise NotImplementedError(f"Unknown algorithm: {cfg.algo.name}")

    policy = policy_cls(
        cfg.algo,
        env.observation_spec,  # 观测空间规格
        env.action_spec,       # 动作空间规格
        env.reward_spec,       # 奖励空间规格
        device=base_env.device  # 设备（默认cuda）
    )

    # 断点续训：加载checkpoint恢复策略、优化器和value normalizer
    resumed_frames = 0
    resumed_evaluation_count = 0
    ckpt = None
    resume_path = cfg.get("resume", None)
    if resume_path is not None:
        logging.info(f"Loading checkpoint from: {resume_path}")
        ckpt = torch.load(resume_path, map_location=base_env.device)
        policy.load_state_dict(ckpt)
        import re
        stored_frames = (
            ckpt.get("_training_frames", None)
            if isinstance(ckpt, dict)
            else None
        )
        match = re.search(r'checkpoint_(\d+)\.pt', str(resume_path))
        if stored_frames is not None:
            resumed_frames = int(stored_frames)
            logging.info(f"Resumed from {resumed_frames:,} stored frames")
        elif match:
            resumed_frames = int(match.group(1))
            logging.info(f"Resumed from {resumed_frames:,} frames")
        if isinstance(ckpt, dict):
            resumed_evaluation_count = int(ckpt.get("_evaluation_count", 0))

    curriculum_manager = None
    curriculum_cfg = cfg.task.get("curriculum", {})
    promotion_cfg = curriculum_cfg.get("promotion", {})
    if (
        bool(curriculum_cfg.get("enabled", False))
        and str(promotion_cfg.get("mode", "fixed_frames")) == "performance"
    ):
        from omni_drones.envs.net_capture.curriculum import PerformanceCurriculum

        curriculum_manager = PerformanceCurriculum(
            list(curriculum_cfg.get("stages", [])),
            required_consecutive_evals=int(
                promotion_cfg.get("required_consecutive_evals", 3)
            ),
            manual_stage=int(curriculum_cfg.get("manual_stage", -1)),
        )
        if curriculum_manager.manual_stage >= 0:
            logging.warning(
                "Curriculum manual_stage=%s freezes training at stage %s; "
                "automatic promotion is disabled. Use manual_stage=-1 for the "
                "full curriculum.",
                curriculum_manager.manual_stage,
                curriculum_manager.stage_name,
            )
        required_eval_envs = int(promotion_cfg.get("evaluation_scenarios", 32))
        if curriculum_manager.manual_stage < 0 and base_env.num_envs != required_eval_envs:
            raise ValueError(
                "Automatic performance curriculum requires "
                f"task.env.num_envs={required_eval_envs}, got "
                f"{base_env.num_envs}."
            )
        stored_curriculum_state = (
            ckpt.get("_curriculum_state")
            if isinstance(ckpt, dict)
            else None
        )
        if stored_curriculum_state is not None:
            curriculum_manager.load_state_dict(stored_curriculum_state)
            logging.info(
                "Restored performance curriculum: %s",
                curriculum_manager.state_dict(),
            )
        else:
            curriculum_manager.set_total_frames(resumed_frames)
            if resumed_frames:
                curriculum_manager.stage_start_frame = resumed_frames
                logging.warning(
                    "Resume checkpoint has no _curriculum_state; performance "
                    "curriculum starts a fresh stage budget at the selected stage."
                )
        base_env.set_curriculum_stage(curriculum_manager.stage_index)

    if hasattr(base_env, "set_curriculum_frames"):
        base_env.set_curriculum_frames(resumed_frames)
        logging.info(
            "Curriculum synchronized to %s absolute frames (stage=%s)",
            f"{resumed_frames:,}",
            getattr(base_env, "curriculum_stage", 0),
        )

    # 批次配置（环境数 × 训练间隔 = 每个批次的帧数）
    frames_per_batch = env.num_envs * int(cfg.algo.train_every)
    requested_total_frames = int(cfg.get("total_frames", -1))
    total_frames = requested_total_frames
    if requested_total_frames > 0:
        # Treat total_frames as a minimum budget. Rounding down made a 2M run
        # stop at 1,998,848 frames, just below the stage-zero eligibility gate.
        total_frames = (
            (requested_total_frames + frames_per_batch - 1)
            // frames_per_batch
            * frames_per_batch
        )
        if total_frames != requested_total_frames:
            logging.info(
                "Aligned requested total_frames=%s up to batch boundary %s",
                f"{requested_total_frames:,}",
                f"{total_frames:,}",
            )
    if resumed_frames > 0:
        total_frames = max(0, total_frames - resumed_frames)
        logging.info(f"Remaining frames to train: {total_frames:,}")
    max_iters = cfg.get("max_iters", -1)
    eval_interval = cfg.get("eval_interval", -1) # 评估间隔（每N批次评估一次）
    save_interval = cfg.get("save_interval", -1) # 模型保存间隔

    stats_keys = [
        k for k in base_env.observation_spec.keys(True, True)
        if isinstance(k, tuple) and k[0]=="stats"
    ]
    episode_stats = EpisodeStats(stats_keys)

    @torch.no_grad()
    def evaluate(
        seed: int=0,
        exploration_type: ExplorationType=ExplorationType.MODE
    ):
        record_video = cfg.get("record_video", True)

        base_env.enable_render(record_video)
        base_env.eval()
        env.eval()
        env.set_seed(seed)

        render_callback = (
            RenderCallback(interval=2, stop_on_done_env=0)
            if record_video
            else None
        )
        if record_video:
            # Warm RTX/Hydra before the callback starts collecting frames. This
            # avoids a black first frame while keeping physics state unchanged.
            base_env.sim.render()
            base_env.sim.render()

        with set_exploration_type(exploration_type):
            trajs = env.rollout(
                max_steps=int(
                    getattr(base_env, "evaluation_steps", base_env.max_episode_length)
                ),
                policy=policy,
                callback=render_callback,
                auto_reset=True,
                break_when_any_done=False,
                return_contiguous=False,
            )
        base_env.enable_render(not cfg.headless)
        env.reset()

        done = trajs.get(("next", "done"))
        first_done = torch.argmax(done.long(), dim=1).cpu()

        def take_first_episode(tensor: torch.Tensor):
            indices = first_done.reshape(first_done.shape+(1,)*(tensor.ndim-2))
            return torch.take_along_dim(tensor, indices, dim=1).reshape(-1)

        traj_stats = {
            k: take_first_episode(v)
            for k, v in trajs[("next", "stats")].cpu().items()
        }

        info = {
            "eval/stats." + k: torch.mean(v.float()).item()
            for k, v in traj_stats.items()
        }
        gate_metrics = {
            k: torch.mean(v.float()).item() for k, v in traj_stats.items()
        }
        if "cruise_speed" in traj_stats:
            gate_metrics["cruise_speed"] = torch.median(
                traj_stats["cruise_speed"].float()
            ).item()
        gate_metrics["success_rate"] = gate_metrics.get("stage_success", 0.0)
        gate_metrics["failure_rate"] = gate_metrics.get("failure", 0.0)
        empty_episodes = gate_metrics.get("empty_episode", 0.0)
        loaded_episodes = gate_metrics.get("loaded_episode", 0.0)
        gate_metrics["empty_success_rate"] = (
            gate_metrics.get("empty_success", 0.0) / empty_episodes
            if empty_episodes > 0.0
            else 0.0
        )
        gate_metrics["loaded_success_rate"] = (
            gate_metrics.get("loaded_success", 0.0) / loaded_episodes
            if loaded_episodes > 0.0
            else 0.0
        )
        far_episodes = gate_metrics.get("far_episode", 0.0)
        gate_metrics["far_success_rate"] = (
            gate_metrics.get("far_success", 0.0) / far_episodes
            if far_episodes > 0.0
            else 0.0
        )
        capture_events = gate_metrics.get("capture_event", 0.0)
        gate_metrics["capture_impact_speed"] = (
            gate_metrics.get("capture_impact_speed", 0.0) / capture_events
            if capture_events > 0.0
            else 999.0
        )

        if record_video:
            video_array = render_callback.get_video_array(axes="t c h w")
            # Hydra may emit a blocky initialization artifact in callback frame
            # zero even after renderer warm-up. Physics begins at frame one.
            if len(video_array) > 1:
                video_array = video_array[1:]
            info["recording"] = wandb.Video(
                video_array,
                fps=0.5 / (cfg.sim.dt * cfg.sim.substeps),
                format="mp4"
            )

        return info, gate_metrics

    def current_stage_index() -> int:
        return int(getattr(base_env, "curriculum_stage", 0))

    def compact_metric(metrics, name: str) -> str:
        value = metrics.get(name)
        return "-" if value is None else f"{float(value):.3f}"

    def log_evaluation_summary(gate_metrics, frames: int, label: str = "eval"):
        stage = current_stage_index()
        if stage == 0:
            fields = (
                ("success", "success_rate"),
                ("fail", "failure_rate"),
                ("cruise", "cruise_speed"),
                ("align", "cruise_alignment"),
                ("near_speed", "near_speed"),
                ("staging_s", "time_to_staging"),
                ("action_sat", "action_saturation"),
            )
        elif stage == 1:
            fields = (
                ("success", "success_rate"),
                ("capture", "capture_event"),
                ("impact", "capture_impact_speed"),
                ("fail", "failure_rate"),
                ("action_sat", "action_saturation"),
            )
        else:
            fields = (
                ("success", "success_rate"),
                ("far", "far_success_rate"),
                ("capture", "capture_event"),
                ("miss", "miss_failure"),
                ("drop", "drop_failure"),
                ("impact", "capture_impact_speed"),
                ("fail", "failure_rate"),
                ("action_sat", "action_saturation"),
            )
        values = " ".join(
            f"{display}={compact_metric(gate_metrics, key)}"
            for display, key in fields
        )
        logging.info(
            "%s | frame=%s stage=%s | %s",
            label,
            f"{int(frames):,}",
            stage,
            values,
        )

    if cfg.get("eval_only", False):
        logging.info("Evaluation-only mode; skipping data collection and policy updates.")
        info = {"env_frames": resumed_frames}
        eval_info, gate_metrics = evaluate()
        info.update(eval_info)
        run.log(info)
        log_evaluation_summary(gate_metrics, resumed_frames, "eval-only")
        wandb.finish()
        simulation_app.close()
        return

    if cfg.get("eval_at_start", True):
        logging.info("Initial evaluation at 0 training iterations.")
        initial_info = {"env_frames": resumed_frames}
        eval_info, gate_metrics = evaluate(seed=0)
        initial_info.update(eval_info)
        run.log(initial_info)
        log_evaluation_summary(gate_metrics, resumed_frames, "initial-eval")

    # 数据收集器（TorchRL同步收集，按批次获取环境交互数据）
    collector = SyncDataCollector(
        env,
        policy=policy,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        device=cfg.sim.device,
        return_same_td=True,
    )

    # 训练循环（进度条可视化）
    configured_iters = (
        total_frames // frames_per_batch if total_frames > 0 else None
    )
    if max_iters > 0:
        planned_iters = (
            min(configured_iters, max_iters)
            if configured_iters is not None
            else max_iters
        )
    else:
        planned_iters = configured_iters

    pbar = tqdm(
        collector,
        total=planned_iters,
        dynamic_ncols=True,
    )
    training_started_at = time.perf_counter()
    console_log_interval = max(
        1,
        int(console_cfg.get("train_interval", cfg.get("eta_log_interval", 50))),
    )

    def format_duration(seconds: float) -> str:
        seconds = max(0, int(seconds))
        days, seconds = divmod(seconds, 86400)
        hours, seconds = divmod(seconds, 3600)
        minutes, seconds = divmod(seconds, 60)
        if days:
            return f"{days}d {hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def training_summary(info, frames: int, eta_seconds) -> str:
        stage = current_stage_index()
        stage_frames = (
            curriculum_manager.frames_in_stage
            if curriculum_manager is not None
            else frames
        )
        fields = [
            f"train | frame={frames:,}",
            f"stage={stage}",
            f"stage_frame={stage_frames:,}",
            f"fps={float(info['rollout_fps']):.0f}",
            f"success={compact_metric(info, 'train/stats.stage_success')}",
            f"fail={compact_metric(info, 'train/stats.failure')}",
        ]
        if stage == 0:
            fields.extend(
                [
                    f"distance={compact_metric(info, 'train/stats.staging_error')}",
                    f"cruise={compact_metric(info, 'train/stats.cruise_speed')}",
                    f"near={compact_metric(info, 'train/stats.near_speed')}",
                ]
            )
        else:
            fields.extend(
                [
                    f"capture={compact_metric(info, 'train/stats.capture_event')}",
                    f"drop={compact_metric(info, 'train/stats.drop_failure')}",
                ]
            )
        fields.append(
            f"eta={format_duration(eta_seconds)}"
            if eta_seconds is not None
            else "eta=unknown"
        )
        return " | ".join(fields)

    env.train()

    project_root = Path(__file__).resolve().parents[1]
    export_cfg = curriculum_cfg.get("export", {})
    export_enabled = bool(export_cfg.get("enabled", False))
    export_root = Path(str(export_cfg.get(
        "root_dir", "checkpoints/netcapture_curriculum"
    )))
    if not export_root.is_absolute():
        export_root = project_root / export_root
    run_id = str(getattr(run, "id", None) or run.name)
    archive_dir = export_root / "runs" / run_id
    latest_dir = export_root / "latest"
    manifest = {
        "run_id": run_id,
        "task": str(cfg.task.name),
        "algorithm": str(cfg.algo.name),
        "resume": str(resume_path) if resume_path is not None else None,
        "exports": [],
    }

    def checkpoint_state(frames: int):
        state = policy.state_dict()
        if hasattr(base_env, "set_curriculum_frames") and isinstance(state, dict):
            state = dict(state)
            state["_training_frames"] = int(frames)
            if curriculum_manager is not None:
                curriculum_manager.set_total_frames(frames)
                state["_curriculum_state"] = curriculum_manager.state_dict()
                state["_curriculum_stage"] = int(
                    curriculum_manager.stage_index
                )
                state["_curriculum_stage_name"] = curriculum_manager.stage_name
                state["_evaluation_count"] = int(evaluation_count)
            state["_source_run_id"] = run_id
        return state

    def atomic_torch_save(state, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(path.name + f".tmp-{os.getpid()}")
        torch.save(state, temp_path)
        os.replace(temp_path, path)

    def atomic_json_save(data, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(path.name + f".tmp-{os.getpid()}")
        with temp_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
        os.replace(temp_path, path)

    def export_curriculum_checkpoint(
        frames: int,
        stage_index: int,
        stage_name: str,
        *,
        blocked: bool = False,
        final: bool = False,
    ):
        if not export_enabled:
            return
        state = checkpoint_state(frames)
        filename = (
            f"blocked_stage_{stage_index}_{stage_name}.pt"
            if blocked
            else f"stage_{stage_index}_{stage_name}.pt"
        )
        archive_path = archive_dir / filename
        latest_path = latest_dir / filename
        atomic_torch_save(state, archive_path)
        if bool(export_cfg.get("update_latest", True)):
            atomic_torch_save(state, latest_path)
        if final:
            atomic_torch_save(state, archive_dir / "final.pt")
            if bool(export_cfg.get("update_latest", True)):
                atomic_torch_save(state, latest_dir / "final.pt")
        manifest["exports"].append(
            {
                "stage_index": int(stage_index),
                "stage_name": stage_name,
                "frames": int(frames),
                "blocked": bool(blocked),
                "final": bool(final),
                "archive": str(archive_path),
                "latest": str(latest_path),
            }
        )
        manifest["curriculum_state"] = (
            curriculum_manager.state_dict()
            if curriculum_manager is not None
            else None
        )
        atomic_json_save(manifest, archive_dir / "manifest.json")
        if bool(export_cfg.get("update_latest", True)):
            atomic_json_save(manifest, latest_dir / "manifest.json")
        logging.info("Exported curriculum checkpoint to %s", archive_path)

    def process_curriculum_evaluation(
        gate_metrics, frames: int, info: dict
    ) -> bool:
        """Record one gate evaluation and return whether training must stop."""
        if curriculum_manager is None:
            return False
        decision = curriculum_manager.record_evaluation(gate_metrics)
        gate_failures = list(decision.failed_metrics) + [
            f"missing:{name}" for name in decision.missing_metrics
        ]
        logging.info(
            "Curriculum gate: decision=%s, stage=%s (%s), frames_in_stage=%s, "
            "eligible=%s, metrics_passed=%s, streak=%s/%s, failures=%s",
            decision.kind,
            decision.stage_index,
            decision.stage_name,
            f"{decision.frames_in_stage:,}",
            decision.eligible,
            decision.gate_passed,
            decision.consecutive_passes,
            curriculum_manager.required_consecutive_evals,
            gate_failures or "none",
        )
        info["curriculum/stage"] = float(curriculum_manager.stage_index)
        info["curriculum/frames_in_stage"] = float(
            curriculum_manager.frames_in_stage
        )
        info["curriculum/consecutive_passes"] = float(
            curriculum_manager.consecutive_passes
        )
        info["curriculum/gate_stage"] = float(decision.stage_index)
        info["curriculum/gate_streak"] = float(decision.consecutive_passes)
        info["curriculum/gate_passed"] = float(decision.gate_passed)
        info["curriculum/gate_eligible"] = float(decision.eligible)
        for name, value in gate_metrics.items():
            info[f"curriculum/gate.{name}"] = float(value)
        if not decision.changed:
            return False
        if decision.kind == "advanced" and hasattr(
            policy, "on_curriculum_stage_change"
        ):
            reset_info = policy.on_curriculum_stage_change()
            logging.info(
                "Curriculum exploration reset: action_std=%s, "
                "parameters=%s; value normalizer cleared",
                reset_info.get("action_std"),
                reset_info.get("parameters_reset"),
            )
        export_curriculum_checkpoint(
            frames,
            decision.stage_index,
            decision.stage_name,
            blocked=decision.kind == "blocked",
            final=decision.kind == "completed",
        )
        if decision.kind == "advanced":
            base_env.set_curriculum_stage(curriculum_manager.stage_index)
            env.reset()
            return False
        logging.info(
            "Curriculum terminal decision: %s stage=%s (%s)",
            decision.kind,
            decision.stage_index,
            decision.stage_name,
        )
        return True

    curriculum_stop_requested = False
    evaluation_count = resumed_evaluation_count
    last_eval_frames = None
    for i, data in enumerate(pbar):
        absolute_frames = resumed_frames + collector._frames
        if curriculum_manager is not None:
            curriculum_manager.set_total_frames(absolute_frames)
        if hasattr(base_env, "set_curriculum_frames"):
            # The collected batch used the previous boundary. This value is now
            # active for the next rollout and for the periodic evaluation below.
            base_env.set_curriculum_frames(absolute_frames)

        # 1. 收集训练指标（奖励、episode长度等）
        info = {"env_frames": absolute_frames, "rollout_fps": collector._fps}
        episode_stats.add(data.to_tensordict())

        if len(episode_stats) >= base_env.num_envs:
            stats = {
                "train/" + (".".join(k) if isinstance(k, tuple) else k): torch.mean(v.float()).item()
                for k, v in episode_stats.pop().items(True, True)
            }
            info.update(stats)

        # 2. 执行算法训练（如PPO的clip更新）
        info.update(policy.train_op(data.to_tensordict()))

        # 3. 先保存模型，避免评估/RTX异常丢失整个周期的训练进度
        if save_interval > 0 and (
            i == 0 or (i + 1) % save_interval == 0
        ):
            try:
                ckpt_path = os.path.join(run_dir, f"checkpoint_{absolute_frames}.pt")
                atomic_torch_save(
                    checkpoint_state(absolute_frames), Path(ckpt_path)
                )
                logging.info(f"Saved checkpoint to {str(ckpt_path)}")
            except AttributeError:
                logging.warning(
                    f"WARNING: Policy {policy} does not implement `.state_dict()`. "
                    "Checkpoint NOT saved!"
                )

        # 4. 评估（生成视频，上传到WandB）
        if eval_interval > 0 and (i + 1) % eval_interval == 0:
            logging.info(f"Eval at {absolute_frames} steps.")
            eval_info, gate_metrics = evaluate(seed=evaluation_count % 3)
            evaluation_count += 1
            last_eval_frames = absolute_frames
            info.update(eval_info)
            log_evaluation_summary(gate_metrics, absolute_frames)
            curriculum_stop_requested = process_curriculum_evaluation(
                gate_metrics, absolute_frames, info
            )
            env.train()
            base_env.train()

        completed_iters = i + 1
        elapsed_seconds = time.perf_counter() - training_started_at
        avg_iteration_seconds = elapsed_seconds / completed_iters
        eta_seconds = None
        estimated_finish = None
        if planned_iters is not None:
            remaining_iters = max(planned_iters - completed_iters, 0)
            eta_seconds = remaining_iters * avg_iteration_seconds
            estimated_finish = datetime.now() + timedelta(seconds=eta_seconds)

        info["time/elapsed_sec"] = elapsed_seconds
        info["time/avg_iteration_sec"] = avg_iteration_seconds
        if eta_seconds is not None:
            info["time/eta_sec"] = eta_seconds

        # 5. 日志写入WandB
        run.log(info)
        if metrics_path:
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(info, default=lambda value: float(value)) + "\n")

        postfix = {
            "fps": f"{collector._fps:.0f}",
            "frames": absolute_frames,
            "elapsed": format_duration(elapsed_seconds),
        }
        if eta_seconds is not None:
            postfix["remaining"] = format_duration(eta_seconds)
            postfix["finish"] = estimated_finish.strftime("%m-%d %H:%M")
        pbar.set_postfix(postfix)

        should_log_console = (
            completed_iters == 1
            or completed_iters % console_log_interval == 0
            or (
                planned_iters is not None
                and completed_iters >= planned_iters
            )
        )
        if should_log_console:
            pbar.write(training_summary(info, absolute_frames, eta_seconds))

        if max_iters > 0 and i >= max_iters - 1:
            break
        if curriculum_stop_requested:
            break

    absolute_frames = resumed_frames + collector._frames
    if hasattr(base_env, "set_curriculum_frames"):
        base_env.set_curriculum_frames(absolute_frames)
    if cfg.get("final_eval", True) and last_eval_frames != absolute_frames:
        logging.info(f"Final Eval at {absolute_frames} steps.")
        info = {"env_frames": absolute_frames}
        eval_info, gate_metrics = evaluate(seed=evaluation_count % 3)
        evaluation_count += 1
        info.update(eval_info)
        log_evaluation_summary(gate_metrics, absolute_frames, "final-eval")
        process_curriculum_evaluation(gate_metrics, absolute_frames, info)
        run.log(info)

    try:
        ckpt_path = os.path.join(run_dir, "checkpoint_final.pt")
        atomic_torch_save(checkpoint_state(absolute_frames), Path(ckpt_path))

        model_artifact = wandb.Artifact(
            f"{cfg.task.name}-{cfg.algo.name.lower()}",
            type="model",
            description=f"{cfg.task.name}-{cfg.algo.name.lower()}",
            metadata=dict(cfg))

        model_artifact.add_file(ckpt_path)
        wandb.save(ckpt_path)
        run.log_artifact(model_artifact)

        logging.info(f"Saved checkpoint to {str(ckpt_path)}")
    except AttributeError:
        logging.warning(f"Policy {policy} does not implement `.state_dict()`")

    wandb.finish()

    simulation_app.close()


if __name__ == "__main__":
    main()
