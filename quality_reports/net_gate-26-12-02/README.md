# NetGate 四机携空网单门实验

在 Isaac Sim 4.1.0（`4.1.14801.71533b68.gl`）、Conda `sim`（Python 3.10.20）和 RTX 4070 Ti 上完成。任务注册名为 `NetGate`，场景使用 4 架 Hummingbird、4 根各 12 节的吊索和一张 6 × 6 节点柔性空网。场地为 30 m × 30 m，两根静态圆柱直径 0.5 m、高 6 m，门内净宽 6 m。训练时测得初始最大横向占用 1.830 m，居中时两侧名义净空各 2.085 m。

## 模型与验收口径

- 复用现有绳网关节树和软连接。PhysX 4.1 恢复弯曲模板的关节坐标时，可能重建出不同的网节点位置。`NetGate` 恢复场景定义的初始关节构型，刷新 GPU 链节位姿，再让网在重力下自然下垂。单环境 100 次及四环境各 20 次重置，每次后续跑 24 步。重置相对位置最大误差约 2.4 mm，重置后的最大绳端偏差约 2.4 mm，短回合中最大约 0.103 m，低于 0.25 m 阈值。 [单环境日志](verification/reset_1env.log) · [四环境日志](verification/reset_4env.log)
- 4 架机、各吊索节、各网格边分别计算保守包络，并检验相邻物理步的扫掠范围。碰柱优先于成功。绕柱、越顶以及后端仍未越过柱体后缘都不能判通过。等整队过门且网中心到达门后 `x=2.5 m` 才记成功。碰撞判定采用保守包络，边界处可能提前判碰。轨迹扫掠检查针对相邻物理采样。回归使用从 Isaac Sim 场景读取的组件包络配合人工构造的几何情形，实际整队飞行由独立评估验证。
- MAPPO 使用共享 actor 和集中 critic。各机观测含自身位姿、速度和朝向、对应网角偏差、控制参考误差及速度、网中心、起点和机位标识。动作是三轴有界速度残差，Lee 控制器执行带编队参考和载荷前馈的跟踪。参考提供固定前进速度，策略学习在此基础上调整。团队奖励包含净向前进进度、横偏、连接偏差、动作代价及终局奖励。首次更新前，带前进参考的未训练策略在例行验证中已经能够过门，因此本实验没有证明学习是实现通过的必要条件。 [任务配置](../../cfg/task/NetGate.yaml) · [算法配置](../../cfg/algo/mappo_net_gate.yaml)

## 训练与独立评估

训练使用 16 个并行环境、种子 37、98,304 环境帧。前 32,768 帧使用居中起点，此后放开起点扰动，纵向 ±0.25 m、横向 ±1.15 m。三个候选检查点在开发集种子 `31000–31019` 上均取得 20/20。根据完整通过次数和平均完成步数选择 98,304 帧检查点，三个候选的平均步数依次为 367.00、365.40、364.85。

冻结权重，从磁盘重新加载选定检查点，在留出集种子 `41000–41099` 生成的 100 个起点上评估。随机种子用于生成起点，随后使用确定性动作。

| 回合 | 完整通过 | 碰柱 | 其他未通过 | 通过用步范围 |
| --- | ---: | ---: | ---: | --- |
| 100 | **100** | 0 | 0 | 353–378 物理步 |

通过数达到 90/100 的第一版验收线。留出集无实际失败回合，视频为编号 41001 的成功回放。

- [选定检查点](evaluation/checkpoint_98304.pt) · [逐回合 CSV](evaluation/holdout.csv) · [汇总 JSON](evaluation/holdout.json)
- [训练曲线](training/curves.png) · [训练指标 CSV](training/metrics.csv) · [训练日志](training/train.log)
- [代表性视频](evaluation/episode_41001.mp4)

## 复现命令

从仓库根目录运行。选定检查点和代表回放随实验报告归档。下列命令可重新生成结果。

```bash
conda activate sim
python scripts/test/check_net_gate.py --envs 1 --resets 100
python scripts/test/check_net_gate.py --envs 4 --resets 20

mkdir -p quality_reports/net_gate-26-12-02/training
export WANDB_DIR="$PWD/quality_reports/net_gate-26-12-02/training"
(
  cd scripts
  python train.py task=NetGate algo=mappo_net_gate headless=true record_video=false \
    wandb.mode=offline total_frames=98304 eval_interval=16 save_interval=16 \
    console.train_interval=8 seed=37 hydra.run.dir=../quality_reports/net_gate-26-12-02/training/hydra
)

checkpoint=quality_reports/net_gate-26-12-02/evaluation/checkpoint_98304.pt
python scripts/eval_net_gate.py "$checkpoint" quality_reports/net_gate-26-12-02/evaluation
python scripts/eval_net_gate.py "$checkpoint" quality_reports/net_gate-26-12-02/evaluation --video-seed 41001
```

重训时，使用新 W&B 运行目录 `files/` 中的三个候选检查点，分别运行 `scripts/eval_net_gate.py <候选检查点> <输出目录> --suite development --episodes 20`，按完整通过次数和平均完成步数选模，然后运行留出评估。
