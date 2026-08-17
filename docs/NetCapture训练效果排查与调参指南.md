# NetCapture 训练效果排查与调参指南

## 1. 正式训练命令

在 `OmniDrones/scripts` 目录下执行：

```bash
python train.py \
  algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  task.guidance.enabled=true \
  task.domain_randomization.enabled=false \
  task.curriculum.manual_stage=-1 \
  task.curriculum.promotion.mode=performance \
  task.curriculum.export.enabled=true \
  task.env.num_envs=32 \
  total_frames=94_000_000 \
  eval_interval=500 \
  save_interval=500 \
  headless=true \
  record_video=true \
  wandb.mode=offline \
  wandb.run_name=NetCaptureCloth-residual-static-target-v1
```

注意：

- 当前 `scripts/train.yaml` 中没有声明 `eval_at_start`，但训练代码默认会在启动时评估，因此通常不需要在命令行中添加该参数。
- 如果需要显式覆盖未在 Hydra 配置中声明的字段，应使用 `+eval_at_start=true`，而不是 `eval_at_start=true`。
- 新版环境的控制语义、观测维度和奖励已经改变，不要加载旧的 stage-0 checkpoint。
- 自动课程使用 32 个固定评估场景，因此 `manual_stage=-1` 时应保持 `num_envs=32`。

新版 checkpoint 可以通过在命令末尾增加以下参数恢复：

```bash
resume=/absolute/path/to/checkpoint.pt
```

课程 checkpoint 默认导出到：

```text
checkpoints/netcapture_curriculum/latest/
checkpoints/netcapture_curriculum/runs/<wandb-run-id>/
```

## 2. 基本排查原则

训练效果不佳时，应按以下顺序排查：

1. 物理稳定性和 reset 是否正常。
2. 确定性引导器是否能单独完成接近和制动。
3. 释放和捕获状态机是否正常转移。
4. 奖励的大小和方向是否正确。
5. MAPPO 是否存在学习率、探索方差或动作饱和问题。

不要一看到成功率较低就同时修改物理参数、奖励和 MAPPO 参数。每次只改一组相关参数，否则无法判断哪项修改真正有效。

## 3. 正式训练前的必要检查

### 3.1 纯确定性引导器评估

新策略的确定性动作均值接近零，因此未训练策略的评估基本等价于“确定性引导器+零残差”。

```bash
python train.py \
  algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  task.guidance.enabled=true \
  task.curriculum.manual_stage=0 \
  task.env.num_envs=32 \
  eval_only=true \
  headless=true \
  record_video=true \
  viewer.resolution="[1280,720]" \
  wandb.mode=offline \
  wandb.run_name=NetCaptureCloth-guidance-baseline
```

正常情况下，视频应该明显出现：

1. 无人机携网向目标方向平移。
2. 远距离速度接近 `2.0 m/s`。
3. 距离预捕获点约 `3 m` 后开始制动。
4. 进入 `0.5 m` 范围时速度已明显降低。
5. 最终在目标下方稳定保持。

如果该测试中绳网完全不移动、明显飞向错误方向或无法制动，问题在引导器、控制器或物理环境，而不在 MAPPO。此时不应开始长时间训练。

### 3.2 空网平衡和 reset 测试

```bash
python scripts/test/test_net_capture_cloth_scene.py \
  --resets 100 \
  --steps 625 \
  --no-video \
  --lee-hover \
  --assert-equilibrium
```

验收目标：

- 100 次 reset 不出现 NaN/Inf。
- 空网保持约 10 秒时，网心漂移 `<0.15 m`。
- 网心速度 `<0.10 m/s`。
- 连接误差不超过安全限制。

### 3.3 预装载荷测试

```bash
python scripts/test/test_net_capture_cloth_scene.py \
  --steps 625 \
  --no-video \
  --lee-hover \
  --preloaded \
  --assert-loaded
```

验收目标：

- 目标和网心的相对速度 `<0.20 m/s`。
- 无人机不会因目标重量而持续下降。
- 不触发连接误差或安全终止。

## 4. 重点训练指标

| 指标 | 正常趋势 | 异常含义 |
|---|---|---|
| `train/stats.staging_error` | 前 1–2M 帧持续下降 | 绳网没有接近预捕获点 |
| `train/stats.cruise_speed` | 远距离逐渐达到 `1.5–2.2 m/s` | 巡航太慢或残差在抵消引导 |
| `train/stats.cruise_alignment` | 逐渐接近 1 | 速度方向没有指向预捕获点 |
| `train/stats.near_speed` | 小于 `0.25 m/s` | 制动太晚或近场阻尼不足 |
| `train/stats.time_to_staging` | 10 m 场景小于约 9 s | 巡航太慢或路径不直 |
| `train/stats.release_progress` | 到达后逐渐到达 1 | 释放条件中有某项持续不满足 |
| `train/stats.capture_hold_progress` | 捕获后逐渐到达 1 | 捕获后目标不稳定或掉落 |
| `train/stats.capture_event` | 捕获阶段逐渐增加 | 没有形成有效入网 |
| `train/stats.capture_impact_speed` | 小于 `0.75 m/s` | 目标落下或网面上兜速度过大 |
| `train/stats.miss_failure` | 逐渐降低 | 目标从网边缘或错误方向穿过 |
| `train/stats.drop_failure` | 逐渐降低 | 捕获后载荷补偿或振荡抑制不足 |
| `action/scale_mean` | 始终 `>=0.08` | 探索标准差配置没有生效 |
| `train/stats.action_saturation` | 最好 `<0.05` | 动作方差或残差范围过大 |
| `train/stats.attachment_error` | 远离安全阈值 | 绳端连接不稳定 |
| `train/stats.virtual_edge_error` | 远离安全阈值 | 网面变形或振荡过大 |

本任务使用残差强化学习，因此 `action/mean` 接近零不一定是问题。零残差表示不修正确定性引导器。应优先观察网心距离和视频中的实际运动，不要只看动作均值。

## 5. 常见问题及简单改善方法

### 5.1 一直原地悬停

首先检查：

- 是否使用 `algo=mappo_netcapture`。
- 是否使用 `task=NetCapture/NetCaptureCloth`。
- `task.guidance.enabled` 是否为 `true`。
- `reward_mode` 是否为 `capture_v2`。
- 是否错误加载了旧 checkpoint。
- 纯确定性引导器评估中绳网是否移动。

如果确定性引导器也不移动，不要调整 MAPPO 奖励，应检查引导速度、Lee 指令和质量前馈是否真正传入控制器。

如果引导器能移动，但训练后策略不移动，通常是残差动作在抵消引导速度。可尝试：

```yaml
guidance:
  residual_velocity_scale: [0.3, 0.3, 0.2]

guided_reward:
  residual_weight: 0.05
```

即将残差范围由 `[0.5, 0.5, 0.3]` 缩小，并将残差惩罚由 `0.02` 提高到 `0.05`。

### 5.2 接近速度太快、经常越过目标

优先尝试：

```yaml
capture:
  brake_distance: 4.0
  near_speed: 0.15

guidance:
  near_velocity_gain: 0.7
```

调整含义：

- `brake_distance: 3.0 -> 4.0`：更早开始制动。
- `near_speed: 0.2 -> 0.15`：降低近场速度。
- `near_velocity_gain: 0.5 -> 0.7`：增加近场速度阻尼。

建议先只增加 `brake_distance`，观察视频后再决定是否修改其他两项。

### 5.3 飞行速度始终太慢

先确认纯引导器的巡航速度能否接近 `2.0 m/s`。

如果引导器正常，但策略学会降低速度，可尝试：

```yaml
reward_progress_weight: 10.0

guided_reward:
  velocity_weight: 0.8
```

即：

- `reward_progress_weight: 8 -> 10`。
- `velocity_weight: 0.5 -> 0.8`。

如果纯引导器本身也很慢，应检查 `cruise_speed`、`max_command_velocity` 和 `max_command_acceleration`，而不是调整奖励。

### 5.4 到达目标下方但始终不释放

目标释放需要连续 32 步同时满足：

- 平面误差 `<0.25 m`。
- 目标与网面法向间距接近 `0.40 m`。
- 网心速度 `<0.20 m/s`。
- 网面法向量 Z 分量 `>0.90`。

检查：

- `release_progress`。
- `planar_error`。
- `normal_gap`。
- `net_speed`。
- `net_uprightness`。

常见情况：

- `planar_error` 较小，但 `release_progress` 反复清零：通常是速度或网面朝向不稳定。
- `normal_gap` 长期在 `0.30` 或 `0.50`：预捕获高度存在偏差。
- `net_speed` 长期为 `0.22–0.30 m/s`：优先增加阻尼，不要立即放宽释放速度阈值。

网面振荡时可尝试：

```yaml
guidance:
  formation_velocity_gain: 0.5
  vertical_damping: 0.7
```

### 5.5 释放后经常漏捕

重点观察：

- 释放时的 `planar_error`。
- `capture_impact_speed`。
- 目标是否从网的中央区域穿过。
- 网面上兜是否太慢或太快。

如果网面水平居中不足，可尝试：

```yaml
guidance:
  release_planar_gain: 1.2
  release_damping: 0.7
```

如果目标已落过网面而网面上兜过慢，可将：

```yaml
guidance:
  scoop_speed: 0.25
```

如果捕获冲击速度过高，则应向反方向调整：

```yaml
guidance:
  scoop_speed: 0.18
```

`scoop_speed` 建议在 `0.18–0.25 m/s` 范围内逐步尝试，不要一次大幅修改。

### 5.6 已经捕获但很快掉落

首先运行预装载荷测试。

如果预装载荷也会持续下降，应检查：

- 网节点、绳段和目标质量是否与配置一致。
- `capture_phase` 是否真正进入 `CAPTURED`。
- `target_acc` 是否在 `CAPTURED` 状态加入目标质量。
- 是否存在旧的位置偏置补偿。

如果质量前馈正常，但捕获后振荡较大，可以谨慎尝试：

```yaml
capture:
  proxy_damping: 1.2
  proxy_stiffness: 10.0
```

建议先将 `proxy_damping` 由 `1.0` 提高到 `1.2`，如果仍不稳定，再将 `proxy_stiffness` 由 `8.0` 提高到 `10.0`。刚度过大可能引入高频振荡，不要一次增加过多。

### 5.7 reset 后网面剧烈抖动

首先运行空网平衡测试。

简单修改顺序：

1. 将平衡步数从 120 增加到 200。
2. 如果编队位置反馈过强，将 `formation_position_gain: 0.8 -> 0.6`。
3. 如果阻尼不足，将 `formation_velocity_gain: 0.3 -> 0.5`。

```yaml
load_compensation:
  settle_steps: 200

guidance:
  formation_position_gain: 0.6
  formation_velocity_gain: 0.5
```

不要通过恢复 `lee_load_compensation_z` 解决下沉问题。应检查质量前馈和平衡模板。

### 5.8 大量安全终止、NaN 或 GPU 物理异常

检查：

- `attachment_error`。
- `virtual_edge_error`。
- 无人机线速度和角速度。
- 是否使用了过大的编队增益或残差范围。
- 是否修改了网络刚度、捕获代理刚度或碰撞参数。

优先降低：

- `residual_velocity_scale`。
- `formation_position_gain`。
- 过大的 `proxy_stiffness`。

不要首先大幅提高安全阈值。提高阈值只会让不稳定状态持续更久，甚至导致整个 GPU 物理场景被非有限数据污染。

### 5.9 策略标准差过小或动作饱和

当前配置为：

```yaml
action_std_init: 0.25
action_std_min: 0.08
curriculum_action_std_reset: 0.25
entropy_coef: 0.01
```

正常情况下，`action/scale_mean` 不应低于 `0.08`。

如果低于 `0.08`，检查：

- 是否真正加载了 `mappo_netcapture.yaml`。
- 是否运行了旧代码或错误分支。
- 是否从旧 checkpoint 恢复。

如果标准差较大且 `action_saturation` 长期高于 `0.05`，可以将初始和阶段恢复标准差降低到 `0.20`，但建议保留 `action_std_min: 0.08`。

```yaml
action_std_init: 0.20
curriculum_action_std_reset: 0.20
action_std_min: 0.08
```

### 5.10 value loss 剧烈增长或出现 NaN

检查：

- 环境奖励是否出现极端大值。
- 物理状态中是否已经存在 NaN/Inf。
- actor/critic 梯度范数是否持续增长。
- 是否在奖励发生大幅修改后继续使用了旧 value normalizer。

简单的优先调整是将 actor 和 critic 学习率从 `5e-4` 降低到 `3e-4`：

```yaml
actor:
  lr: 0.0003

critic:
  lr: 0.0003
```

如果修改了奖励数量级，建议从新实验开始，或至少重置 value normalizer，不要盲目续训。

### 5.11 课程长期无法晋级

查看控制台中的 `Curriculum gate` 输出，确认具体是哪个指标未通过。

不要只看综合成功率。例如 stage 0 可能出现：

- 成功率较高，但巡航速度太慢。
- 最终能到达，但 `time_to_staging` 超过 9 s。
- 能制动，但 `near_speed` 高于 `0.25 m/s`。
- 引导到达正常，但 `action_saturation` 过高。

可使用单阶段短训练单独排查。

## 6. 单阶段短训练

### 6.1 stage 0：接近和制动

```bash
python train.py \
  algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  task.curriculum.manual_stage=0 \
  task.env.num_envs=8 \
  total_frames=2_000_000 \
  eval_interval=100 \
  save_interval=100 \
  headless=true \
  record_video=true \
  viewer.resolution="[1280,720]" \
  wandb.mode=offline \
  wandb.run_name=NetCapture-debug-approach
```

### 6.2 stage 1：近距离捕获

将上述命令中的阶段修改为：

```bash
task.curriculum.manual_stage=1
```

### 6.3 stage 2：完整远距离捕获

```bash
task.curriculum.manual_stage=2
```

`manual_stage` 模式不会自动晋级，因此适合快速调试和固定阶段参数对比。

## 7. 修改和对比建议

建议遵循以下流程：

1. 保存当前配置和固定评估 seed。
2. 每次只修改一组相关参数。
3. 先训练 `0.5–2M` 帧，不要每次直接训练整个 94M 课程。
4. 同时对比指标、确定性评估和视频。
5. 不要只根据单次 episode 的成功或失败做决定。
6. 如果修改了观测维度、控制语义或奖励结构，应从新策略开始训练。
7. 仅修改小幅增益或引导参数时，可以使用新版 checkpoint 做短期对比，但仍需要重新评估。

## 8. 启动时常见非致命警告

以下警告在当前 Isaac Sim/PyTorch 环境中通常不会阻止 MAPPO 训练：

```text
Disabling PyTorch because PyTorch >= 2.4 is required but found 2.2.2
```

该消息通常来自 `transformers` 对新版 PyTorch 的可选要求，不代表 Isaac Sim 内部的 PyTorch 真的不可用。

```text
Failed to import torchrl C++ binaries
```

该警告主要影响 prioritized replay buffer 等 C++ 扩展功能，当前 MAPPO 训练不使用这些功能。

```text
torch.utils._pytree._register_pytree_node is deprecated
```

该警告是 Tensordict 与 PyTorch 之间的 API 弃用提示，一般不影响训练。

但如果出现以下情况，则不应忽略：

- `CUDA error`。
- `GPU crash is detected`。
- `ERROR_DEVICE_LOST`。
- 大量 PhysX Direct GPU API 非法写入警告。
- MAPPO 明确报告 rollout、reward、value 或 GAE 包含 NaN/Inf。

这些问题应优先停止训练并排查物理状态和 GPU 日志，不应继续长时间收集数据。
