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

    # 批次配置（环境数 × 训练间隔 = 每个批次的帧数）
    frames_per_batch = env.num_envs * int(cfg.algo.train_every)
    requested_total_frames = int(cfg.get("total_frames", -1))
    total_frames = requested_total_frames
    if requested_total_frames > 0:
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

        return info

    def log_evaluation_summary(metrics, frames: int, label: str = "eval"):
        values = " ".join(
            f"{key.removeprefix('eval/stats.')}={value:.3f}"
            for key, value in metrics.items() if key.startswith("eval/stats.")
        )
        logging.info("%s | frame=%s | %s", label, f"{frames:,}", values)

    if cfg.get("eval_only", False):
        logging.info("Evaluation-only mode; skipping data collection and policy updates.")
        info = {"env_frames": resumed_frames}
        info.update(evaluate())
        run.log(info)
        log_evaluation_summary(info, resumed_frames, "eval-only")
        wandb.finish()
        simulation_app.close()
        return

    if cfg.get("eval_at_start", True):
        logging.info("Initial evaluation at 0 training iterations.")
        initial_info = {"env_frames": resumed_frames}
        initial_info.update(evaluate(seed=0))
        run.log(initial_info)
        log_evaluation_summary(initial_info, resumed_frames, "initial-eval")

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
        fields = [
            f"train | frame={frames:,}",
            f"fps={float(info['rollout_fps']):.0f}",
        ]
        fields.extend(
            f"{key.removeprefix('train/stats.')}={value:.3f}"
            for key, value in info.items() if key.startswith("train/stats.")
        )
        fields.append(
            f"eta={format_duration(eta_seconds)}"
            if eta_seconds is not None
            else "eta=unknown"
        )
        return " | ".join(fields)

    env.train()

    def checkpoint_state(frames: int):
        state = policy.state_dict()
        if cfg.algo.name.lower() == "mappo":
            state = dict(state)
            state["_training_frames"] = int(frames)
            state["_evaluation_count"] = int(evaluation_count)
            state["_source_run_id"] = str(getattr(run, "id", None) or run.name)
        return state

    def atomic_torch_save(state, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(path.name + f".tmp-{os.getpid()}")
        torch.save(state, temp_path)
        os.replace(temp_path, path)

    evaluation_count = resumed_evaluation_count
    last_eval_frames = None
    for i, data in enumerate(pbar):
        absolute_frames = resumed_frames + collector._frames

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
            info.update(evaluate(seed=evaluation_count % 3))
            evaluation_count += 1
            last_eval_frames = absolute_frames
            log_evaluation_summary(info, absolute_frames)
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

    absolute_frames = resumed_frames + collector._frames
    if cfg.get("final_eval", True) and last_eval_frames != absolute_frames:
        logging.info(f"Final Eval at {absolute_frames} steps.")
        info = {"env_frames": absolute_frames}
        info.update(evaluate(seed=evaluation_count % 3))
        evaluation_count += 1
        log_evaluation_summary(info, absolute_frames, "final-eval")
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
