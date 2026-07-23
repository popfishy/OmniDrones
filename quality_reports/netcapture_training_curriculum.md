# NetCaptureCloth 飞行课程学习与训练操作

## 1. 为什么必须重新训练

旧运行的奖励允许“保持水平、关闭旋翼、自由坠落”获得正回报，旧 MAPPO
又使用无界 Normal 动作，策略均值已经进入 `action <= -1` 的零推力饱和区。
新的 `flight_v2` 奖励、连接状态和共享 actor 改变了观测维度及策略含义，因此不要
从旧 `mjff6nps` checkpoint 续训。

新的训练入口使用：

```bash
cd /home/yjq/OmniDrones/scripts

python train.py algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  headless=true record_video=true \
  task.env.num_envs=32 \
  total_frames=100_000_000 \
  eval_interval=500 save_interval=500 \
  wandb.mode=offline
```

与 `algo=mappo` 相比，`algo=mappo_netcapture` 仍调用同一个 MAPPO 实现，但启用：

- 四机共享 actor，并保留观测中的无人机 identity；
- tanh-squashed Normal，采样和 PPO `log_prob` 都严格位于 `[-1, 1]`；
- actor 初始动作均值为零，对应保持当前编队位置；
- 初始标准差 `0.15`，在期望速度空间提供适度探索。

`NetCaptureCloth` 不再让策略直接控制 16 个裸旋翼。每架无人机仍输出 4 维动作，但
语义改为：

```text
[vx, vy, vz, yaw_rate]
```

环境把期望速度积分成持久的位置设定值，Lee 控制器负责姿态、推力分配和位置跟踪。
零动作可以维持编队，RL 专注于四机设定值如何协同移动绳网。设定值误差也加入 actor
和 centralized critic 的状态，保持观测的 Markov 性。针对绳网额外载荷，初始 Z
设定值使用 `+0.8 m` 补偿；GPU 扫描中 180 步后无人机保持在约 `4.15 m`，网面保持
在约 `2.38–3.21 m`。

`eval_interval` 和 `save_interval` 的单位都是训练 iteration。32 环境、
`train_every=64` 时每个 iteration 是 `2048` environment frames，因此上述
`500` 大约对应每 `1.024M` frames 评估录像和保存一次。

## 2. 自动课程的四个阶段

目标位置改为相对“本 episode 重置后的网中心”采样，随机平移整套系统不会再意外
改变任务难度。`manual_stage=-1` 时，`train.py` 使用绝对 environment frames 自动
推进阶段；断点续训会从 checkpoint 内的 `_training_frames` 恢复课程进度。

| 阶段 | 自动起始帧 | 目标相对初始网中心 | 学习重点 | 是否触发捕获成功终止 |
|---|---:|---|---|---|
| 0 `hover` | 0 | XY ±0.15 m，Z 0～0.15 m | 四机建立基础升力、携网悬停 | 否 |
| 1 `lift` | 2M | XY ±0.25 m，Z 0.4～1.0 m | 对称增推、受控爬升 | 否 |
| 2 `approach` | 8M | XY ±0.75 m，Z 0.75～1.75 m | 三维平移并维持网面姿态 | 否 |
| 3 `capture` | 20M | XY ±1.0 m，Z 1.5～2.5 m | 完整空中目标接近与稳定捕获 | 是 |

阶段 3 中，网中心需连续 30 步满足以下条件才算成功：

- 与目标距离小于 `0.25 m`；
- 网中心速度小于 `0.5 m/s`；
- 网面法向与目标方向的点积大于 `0.8`；
- 无人机没有触地。

自动帧数只是默认日程，不代表策略一定已经达到晋级水平。如果某阶段未通过下面的
验收标准，应使用手动阶段训练，而不是让任务继续变难。

## 3. 推荐的手动晋级流程

### 阶段 0：先证明能够携网悬停

```bash
python train.py algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  task.curriculum.manual_stage=0 \
  task.env.num_envs=32 \
  total_frames=2_000_000 \
  eval_interval=250 save_interval=250 \
  headless=true record_video=true wandb.mode=offline
```

至少连续三次评估满足以下条件再晋级：

- `eval/stats.episode_len > 500`；
- 网高度没有持续下降，视频中 600 步内无整体自由坠落；
- `action/saturation_fraction < 0.01`；
- `stats.throttle_mean` 稳定为非零；
- `stats.failure` 接近 0；
- attachment error 稳态显著低于安全阈值 `0.25 m`。

### 阶段 1：携网爬升

选择阶段 0 的最新 checkpoint。`total_frames` 表示期望达到的绝对总帧数，不是额外
增加的帧数：

```bash
python train.py algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  task.curriculum.manual_stage=1 \
  task.env.num_envs=32 \
  total_frames=8_000_000 \
  eval_interval=500 save_interval=500 \
  headless=true record_video=true wandb.mode=offline \
  ++resume=/absolute/path/to/checkpoint_*.pt
```

晋级条件：

- `eval/stats.episode_len > 450`；
- `eval/stats.net_target_dist` 相比 episode 初始值显著下降；
- 视频中网面随四机共同上升，不是单机拉扯或绳端脱离；
- `reward_progress` 的 episode 累积均值为正；
- failure rate 低于 10%，动作饱和率低于 2%。

### 阶段 2：增加 XY 与三维接近

```bash
python train.py algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  task.curriculum.manual_stage=2 \
  task.env.num_envs=32 \
  total_frames=20_000_000 \
  eval_interval=500 save_interval=500 \
  headless=true record_video=true wandb.mode=offline \
  ++resume=/absolute/path/to/previous/checkpoint_*.pt
```

晋级条件：

- 至少三次评估的最终 `net_target_dist < 0.5 m`；
- 网面法向稳定向上，没有通过翻网来缩短中心距离；
- episode length 大于 450，failure rate 低于 10%；
- attachment/virtual-edge residual 没有随训练持续增大。

### 阶段 3：完整捕获

```bash
python train.py algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  task.curriculum.manual_stage=3 \
  task.env.num_envs=32 \
  total_frames=100_000_000 \
  eval_interval=500 save_interval=500 \
  headless=true record_video=true wandb.mode=offline \
  ++resume=/absolute/path/to/previous/checkpoint_*.pt
```

这一阶段重点观察 `stats.success`、目标距离、网速、网面方向以及多次不同 seed 下的
成功率。不要只按单个录像判断；至少用 20 个确定性评估 episode 统计成功率。

## 4. 新奖励的学习契约

`flight_v2` 使用加性奖励：

```text
r = r_distance + r_progress + r_heading + r_upright + r_survival
    + r_effort + r_separation + r_smoothness
```

关键约束：

- 距离尺度从 `3.0` 降到 `0.8`，初始较远处仍有可学习梯度；
- `previous_distance-current_distance` 提供直接的接近进度；
- effort 相对 nominal hover effort `2.6` 计算，关闭旋翼不再享有特殊优势；
- 分离惩罚为独立加性项，不再乘整个奖励；
- 普通坠地或飞出范围直接获得 `-30`；
- 成功连续保持后获得 `+10`；
- 非有限 PhysX 状态仍使用有限安全惩罚，防止污染 GAE/ValueNorm。

可在不启动 Isaac Sim 的情况下先运行学习契约测试：

```bash
cd /home/yjq/OmniDrones
python scripts/test_netcapture_learning_contract.py
```

测试要求悬停单步回报高于自由坠落，并验证 52 步零推力坠落加终止惩罚后的 episode
回报为负，同时检查动作严格有界、`log_prob` 和 entropy 有限。

## 5. 训练中应重点监控的指标

新日志增加：

- `action/mean|min|max|saturation_fraction`：策略采样动作及饱和比例；
- `stats.throttle_mean`、`stats.effort_mean`：执行器实际输出；
- `stats.reward_distance|progress|survival|effort|separation`：奖励分项；
- `stats.attachment_error|virtual_edge_error`：绳端和柔性网约束健康度；
- `stats.success|failure`：捕获与失败事件；
- `stats.curriculum_stage`：当前课程阶段。

出现以下任一现象时应立即停止长训练并回看配置：

- 动作饱和率持续高于 5%；
- throttle 接近 0 且 episode length 约 50；
- return 上升但 net height、target distance 同时恶化；
- attachment error 接近 `0.25 m` 或 virtual-edge error 接近 `0.40 m`；
- 课程晋级后 failure rate 长时间高于 20%。
