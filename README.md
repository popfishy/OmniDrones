![Visualization of OmniDrones](docs/source/_static/visualization.jpg)

---

> **Note:** I greatly appreciate the interest by the community in this project. However, due to several difficulties, this version of the project is hard to maintain and update anymore. I sincerely apologize for the inconvenience. There may or may not be a cleaner refactored version in the future. If you believe it is highly helpful to your research, you are welcomed to contact me by emailing to btx0424@outlook.com.

# OmniDrones

[![IsaacSim](https://img.shields.io/badge/Isaac%20Sim-4.1.0-orange.svg)](https://docs.omniverse.nvidia.com/app_isaacsim/app_isaacsim/overview.html)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://docs.python.org/3/whatsnew/3.7.html)
[![Docs status](https://img.shields.io/badge/docs-passing-brightgreen.svg)](https://omnidrones.readthedocs.io/en/latest/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Discord Forum](https://dcbadge.vercel.app/api/server/J4QvXR6tQj)](https://discord.gg/J4QvXR6tQj)

*OmniDrones* is an open-source platform designed for reinforcement learning research on multi-rotor drone systems. Built on [Nvidia Isaac Sim](https://docs.omniverse.nvidia.com/app_isaacsim/app_isaacsim/overview.html), it features highly efficient and flexible simulation for various research purposes, with a suite of benchmark tasks and algorithm baselines.

For usage and more details, please refer to the [documentation](https://omnidrones.readthedocs.io/en/latest/). Windows is not supported. Welcome to join our [Discord](https://discord.gg/J4QvXR6tQj) for discussions and questions.

## 四机柔性绳网研究

[当前实验与历史归档恢复](quality_reports/README.md) · [科研实验](research/README.md) · [回归测试](tests/README.md)

当前四机运输使用 `NetCaptureCube` 的开放绳网、双环 INDI 与四角受限分配。旧版 `NetCapture`、`NetCaptureCloth`、过门、森林和单绳悬球实验见 Git 标签 `archive/before-cleanup-20261223`。

## 快速开始

以下通用训练命令在 `scripts/` 目录运行。四机运输、捕捉与 MARTS 则从仓库根目录通过 `python -m research.…` 运行，见[科研入口索引](research/README.md)。

```bash
# 单机悬停
python train.py algo=ppo headless=true task=Hover total_frames=200_000_000 task.drone_model.name=DifferentialUAV wandb.mode=offline 

# 单机轨迹跟踪
python train.py algo=ppo headless=true task=Track total_frames=200_000_000 wandb.mode=offline

# 多机前往目标点
python train.py algo=mappo headless=true task=Transport/TransportHover \
  task.drone_model.name=DifferentialUAV \
  total_frames=40_000_000 wandb.mode=offline \
  algo.entropy_coef=0.01 \
  task.action_scale=0.5

python train.py algo=mappo headless=true task=Transport/TransportHover \
    total_frames=100_000_000 wandb.mode=offline \
    algo.share_actor=true \
    algo.num_minibatches=16 \
    algo.train_every=64 \
    algo.ppo_epochs=4 \
    algo.entropy_coef=0.01

python train.py algo=mappo headless=true task=Transport/TransportHover \
    total_frames=100_000_000 wandb.mode=offline \
    algo.share_actor=true algo.num_minibatches=16 \
    algo.train_every=64 algo.ppo_epochs=4 algo.entropy_coef=0.01 \
    save_interval=500 \
    ++resume=/home/yjq/OmniDrones/scripts/wandb/offline-run-20260617_194539-zxtmlloe/files/checkpoint_4098048.pt


# 多机协同搬运 + DifferentialUAV
python train.py algo=mappo headless=true task=Transport/TransportTrack \
  total_frames=40_000_000 wandb.mode=offline \
  algo.entropy_coef=0.01


python train.py algo=mappo headless=true task=Transport/TransportTrack \
  task.drone_model.name=DifferentialUAV \
  total_frames=40_000_000 wandb.mode=offline \
  algo.entropy_coef=0.01
```

四机携网运输回归（在仓库根目录、已配置 Isaac Sim 4.1 的 `sim` 环境运行，不训练策略）：

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python -m research.transport.run straight --arena open --base 5101000 --count 3 \
  --ms 2 --config baseline \
  --output "quality_reports/$(date +%y-%m-%d)-net_indi_smoke"
```

更多训练命令见 [tasks.md](docs/source/demo/tasks.md)。

## Citation

Please cite [this paper](https://arxiv.org/abs/2309.12825) if you use *OmniDrones* in your work:

```bibtex
@misc{xu2023omnidrones,
    title={OmniDrones: An Efficient and Flexible Platform for Reinforcement Learning in Drone Control},
    author={Botian Xu and Feng Gao and Chao Yu and Ruize Zhang and Yi Wu and Yu Wang},
    year={2023},
    eprint={2309.12825},
    archivePrefix={arXiv},
    primaryClass={cs.RO}
}
```

## 衍生项目

1. [VolleyBots](https://github.com/thu-uav/VolleyBots) — 无人机排球平台 [[website](https://volleybots.github.io/)]
2. [HCSP](https://github.com/thu-uav/HCSP) — 无人机排球分层协同自博弈算法 [[website](https://hi-co-self-play.github.io/)]
3. [Multi-UAV Formation](https://github.com/thu-uav/multi-UAV-formation) — 多无人机避障
4. [JuggleRL](https://github.com/thu-uav/JuggleRL_train) — 无人机颠球
5. [SimpleFlight](https://github.com/thu-uav/SimpleFlight) — 无人机零样本 sim2real
6. [Multi-UAV Pursuit-Evasion](https://github.com/thu-uav/Multi-UAV-pursuit-evasion) — 多无人机追逃
7. [NavRL](https://github.com/Zhefan-Xu/NavRL) — 无人机复杂环境安全导航

## 版本说明

The initial release of **OmniDrones** was developed on Isaac Sim 2022.2.0 ([release branch](https://github.com/btx0424/OmniDrones/tree/release)). The current version is developed on Isaac Sim 4.1.0.

The project has gone through significant API changes (Isaac Sim 2023.1.0 brought new sensor support). The `release` branch is maintained for backward compatibility.

## Acknowledgement

Heavily inspired by [Isaac Lab](https://github.com/isaac-sim/IsaacLab).
