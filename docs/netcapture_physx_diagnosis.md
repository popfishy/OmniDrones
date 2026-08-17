# NetCapture 多无人机绳网环境：当前技术基线

> 用途：本文只保留当前有效结论、重大故障、已落地方案、验证结果和后续入口，不再记录全部试错流水。

**项目基线**：OmniDrones

**仿真平台**：NVIDIA Isaac Sim 4.1.0 / PhysX 5 / Direct GPU pipeline

**当前日期**：2026-07-23

**当前主要提交**：`09a8799 feat: teach NetCapture stable staged flight`

## 1. 一页结论

项目目标是训练 4 架四旋翼无人机，通过 4 根实体绳索携带一张 `6×6` 柔性绳网，协同接近并捕获目标。

仓库目前保留两个任务入口：

| 任务 | 当前定位 | 录像方式 |
|---|---|---|
| `NetCapture/NetCapture` | 旧 164 刚体/D6 回归基线 | 无渲染训练；推荐双进程 PhysX trace + RTX replay |
| `NetCapture/NetCaptureCloth` | 当前推荐训练后端 | 支持训练进程内 `evaluate()` 原生 Isaac RTX 录像 |

必须特别说明：`NetCaptureCloth` 目前虽然沿用这个名字，实际启用的是：

```yaml
backend: articulation_tree
```

它不是正在运行的 particle cloth。Isaac Sim 4.1 中 particle cloth 角点 attachment 连接 articulation link 会在首次 PhysX parse 时破坏粒子坐标，因此已按原计划回退为“articulation 生成树 + GPU spring-damper 虚拟边/绳端耦合”。

当前策略也不再直接控制 16 个裸旋翼。每架无人机仍有 4 维动作，但含义已经改为：

```text
[desired vx, desired vy, desired vz, desired yaw_rate]
```

环境积分出位置设定值，再由 `LeePositionController` 完成姿态和旋翼混控。这样 RL 学习的是四机协同运网，而不是先从随机动作重新发明四套底层飞控。

正式训练必须使用：

```text
algo=mappo_netcapture task=NetCapture/NetCaptureCloth
```

不要恢复 2026-07-20 以前的自由坠落 checkpoint：观测维度、actor 共享方式、动作分布及动作语义都已经改变。

## 2. 当前“开启 video 却没有视频”的直接原因

最新运行：

```text
scripts/wandb/offline-run-20260723_150300-619r1jmt
```

W&B 运行记录显示它实际使用了：

```text
algo=mappo
record_video=true
eval_interval=1000
save_interval=500
task.env.num_envs=32
```

该 run 最高到约 `2,029,568` environment frames，而一次 batch 的帧数是：

```text
32 envs × train_every 64 = 2,048 frames/batch
```

第一次录像评估的触发点是：

```text
1000 batches × 2,048 = 2,048,000 frames
```

训练在第一次评估前约 9 个 batch 被停止，所以没有生成 MP4 是当前触发逻辑的正常结果，不是 RTX 又坏了。

三个配置的含义必须区分：

- `record_video=true`：启动时加载 rendering Kit，并允许 `evaluate()` 收集 RTX 帧；它本身不决定频率。
- `eval_interval=N`：每 N 个训练 batch 调用一次 `evaluate()`；只有这里会录视频。
- `save_interval=N`：只保存 checkpoint，不会触发录像。

如果训练被手动中断，程序也不会执行末尾的 final evaluate。

Hydra 的主配置是 `scripts/train.yaml`，不是仓库根的 `cfg/train.yaml`。当前默认值为：

```yaml
record_video: false
eval_interval: 1000
save_interval: 2000
```

因此训练命令应显式写出这些参数，不依赖默认值。离线视频生成后位于：

```text
scripts/wandb/offline-run-*/files/media/videos/
```

## 3. 推荐的循序渐进运行方式

以下命令都先在 `scripts/` 目录运行：

```bash
cd /home/yjq/OmniDrones/scripts
```

### 3.1 第一步：只验证训练内录像链路

用 4 个环境和较短评估间隔，先确认能落盘视频，不用于正式长训练：

```bash
DISPLAY="" python train.py \
  algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  task.curriculum.manual_stage=0 \
  task.env.num_envs=4 \
  total_frames=20_000 \
  eval_interval=20 \
  save_interval=20 \
  headless=true \
  record_video=true \
  viewer.resolution="[640,368]" \
  wandb.mode=offline
```

4 环境时每 batch 为 `4×64=256` frames，因此约在 `5,120` frames 产生第一段周期评估视频。

### 3.2 第二步：固定 hover 课程做短训练

确认录像后，先只训练 stage 0，不要立刻跑完整 1 亿 frames：

```bash
DISPLAY="" python train.py \
  algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  task.curriculum.manual_stage=0 \
  task.env.num_envs=32 \
  total_frames=2_000_000 \
  eval_interval=100 \
  save_interval=100 \
  headless=true \
  record_video=true \
  viewer.resolution="[640,368]" \
  wandb.mode=offline
```

32 环境时每 `eval_interval=100` 大约间隔 `204,800` frames。先观察 hover 是否稳定，再决定是否进入 lift/approach/capture，避免一次长跑后才发现奖励或状态有问题。

### 3.3 只评估已有新格式 checkpoint

```bash
DISPLAY="" python train.py \
  algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  task.env.num_envs=4 \
  eval_only=true \
  resume=/absolute/path/to/checkpoint_XXXX.pt \
  headless=true \
  record_video=true \
  viewer.resolution="[640,368]" \
  wandb.mode=offline
```

这条路径使用同一个 Isaac PhysX 场景和 RTX renderer，不是 matplotlib 模拟视频，也不是旧任务的 trace replay。

## 4. 最初的核心物理问题及结论

### 4.1 “绳索塌缩到 `(0.71,0,0.71)`”是误读

`RigidPrimView.get_world_poses()` 返回：

```python
positions, orientations = view.get_world_poses()
```

旧测试把第二个返回值当成 position。`(0.71,0,0.71)` 实际是绕 Y 轴约 90° 的四元数，不是绳段世界坐标。因此“复杂约束图初始化时把所有绳索拉到该点”不是已证实的 PhysX 根因。

### 4.2 旧任务的真正冲突是 reset 状态所有权

旧 `NetCapture` 每环境有约 164 个独立动态刚体：

- 4 个 drone base；
- 16 个 rotors；
- 48 个 rope segments；
- 36 个 net nodes；
- 60 个 net edge bodies。

训练/评估 reset 会逐个写 pose、linear velocity 和 angular velocity。启用 RTX/Fabric 同步后，失效的 GPU tensor view 可能回退到 USD/CPU PhysX API，从而出现：

```text
PxRigidDynamic::setGlobalPose() ... eENABLE_DIRECT_GPU_API
PxRigidDynamic::setLinearVelocity() ...
PxRigidDynamic::setAngularVelocity() ...
```

对照 `TransportHover` 后确认：Replicator 不是对所有 OmniDrones 任务都不可用；问题是旧 NetCapture 同时重置大量独立刚体，与渲染同步争夺 Direct-GPU 状态所有权。

### 4.3 绳端“穿过无人机”曾是真实 joint geometry 错误

早期 drone↔rope 与 rope↔net 的 D6 `localPos0/localPos1` 都为零，约束的是刚体中心，因此 Capsule 一半会伸到无人机上方。

修复后的关键挂点为：

```text
drone base_link:  (0, 0, -0.06)
rope seg_0 tip:   (-0.045, 0, 0)
rope seg_11 tip:  (+0.045, 0, 0)
net corner:       (0, 0, 0)
```

端点 D6 采用点连接：锁定三轴平移和绳段扭转，允许两个摆动自由度；不再用全锁姿态的 FixedJoint/D6 制造过约束。

### 4.4 旧 RTX replay 的错位是双重变换所有权

旧回放脚本曾直接引用完整 Hummingbird USD，连同 Articulation、RigidBody、Collision 和 rotor joints 一起加载。RTX 场景中的 PhysX 会再次接管无人机变换，而 rope/net 仍按 trace pose 回放，导致视觉错位。

修复方式是把回放中的无人机转换为纯视觉资产，只保留 Xform、Mesh 和 Material。旧任务现可稳定使用：

```text
checkpoint → Direct-GPU PhysX trace → 独立 Isaac RTX pose replay → MP4
```

## 5. 当前 `NetCaptureCloth` 物理架构

### 5.1 为什么没有继续使用 particle cloth

已实现并测试过 `6×6 PhysxParticleClothAPI`、`ClothPrimView` CUDA tensor、四角 attachment 等原型。

实测边界：

- cloth attachment 到普通独立刚体时，初态可保持有限；
- attachment 到 articulation link 时，首次 parse 会产生 stale attachment，粒子坐标迅速到约 `4e4 m` 并变成 NaN；
- 显式 attachment points、延后到 clone 后创建都没有解决。

这是当前 Isaac Sim 4.1/PhysX 版本的接口边界，所以 particle cloth 参数仍保留在 YAML 中作为实验记录，但不参与当前动力学。

### 5.2 当前 articulation-tree fallback

```text
net articulation
├── 36 个 node links
├── 35 条实体 D6 生成树边
└── 25 条剩余闭环边：GPU spring-damper

4 个 tether articulations
└── 每棵：12 个 rope links + 1 架 drone

4 个 rope endpoint ↔ net corner
└── 双向 GPU spring-damper 耦合
```

主要收益：

- 物理约束图无环，可以由 reduced-coordinate articulation 管理；
- reset 只写 5 个 articulation roots、关节位置和速度；
- 不再逐个写全部 rope/net 刚体 pose；
- RTX 评估能与 GPU tensor rollout 保持一致；
- 完整 60 边网格通过 DebugDraw 按 node tensor 绘制，不修改运行中的物理 USD。

多环境 clone 使用 `_post_clone()`：在首次 PhysX parse 前为 env 1..N 独立 author 完整物理树，规避 `GridCloner` 对嵌套/reference articulation 拓扑复制不完整的问题。

### 5.3 当前接触与终止边界

配置中：

```yaml
tree.node_collision: false
tree.ground_collision: false
```

地面仍可见，但当前不参与物理碰撞；episode 会在无人机接近地面前终止。原因是多个 articulation 同时接地曾导致网节点非有限。当前后端优先保证训练状态有限，不应把现状描述成已经完成可靠的网面落地/碰撞捕获。

## 6. 长训练 NaN 的根因和修复

2026-07-20 的 32 环境长训练在约 `14,336` frames 后出现 NaN，随后 MAPPO 报：

```text
cannot reshape tensor of 0 elements into shape [0, 4, -1]
```

reshape 不是根因。故障链是：tether reset 没恢复 joint positions → 摆动跨 episode 累积 → articulation 非有限 → NaN 进入 observation/reward/GAE → 空 minibatch 最后才触发 reshape。

已修复：

- 保存并在 reset 恢复 tether 初始 joint positions/velocities；
- 检查 drone/net position、velocity、effort 和连接残差是否有限；
- 非有限或越过安全域时，在状态仍有限时提前终止并施加 `-30`；
- 不向 PhysX 提交 NaN/Inf spring force；
- MAPPO 在 GAE 前报告非有限 tensor，并安全跳过全 `is_init` 空 minibatch。

当前安全阈值为：

```yaml
max_attachment_error: 0.25
max_virtual_edge_error: 0.40
```

它们来自 Lee hover 启动瞬态标定；真实脱离时残差会快速超过 1 m。

## 7. “策略只会自由坠落”的根因和修复

### 7.1 旧奖励确实鼓励关电机

对 `offline-run-20260720_165105-mjff6nps` 检查确认：约 2.048M 和 4.096M frames 的评估几乎完全一致，策略已经收敛到自由坠落，不是简单的训练时间不足。

旧奖励的问题：

- 初始 target distance 约 2.5 m，`exp(-3×distance)` 目标梯度极小；
- upright 每步约 `+0.1`；
- 零推力没有 effort 代价；
- 普通坠地只终止，没有明确失败惩罚；
- 无界 Normal 的 action `< -1` 又会全部被执行器裁成相同的零推力。

因此水平自由落体约 52 步可得到约 `+5.2`，成为稳定局部最优。

### 7.2 当前 `flight_v2` 奖励

新奖励为加性结构：

- target distance；
- 相邻步 distance progress；
- net heading/alignment；
- drone upright；
- survival；
- 相对 nominal hover 的 effort；
- formation separation；
- action smoothness；
- failure `-30`；
- 满足距离/速度/朝向并保持 30 步后 success `+10`。

同时 MAPPO 使用 tanh-squashed Normal，采样动作和 PPO log-prob 都一致地位于 `[-1,1]`。

纯 Torch 学习契约测试结果：

```text
hover step reward       = 1.1231
far free-fall step      = 0.3153
52-step fall episode    = -13.9179
```

### 7.3 当前闭环飞控

单一固定 rotor command 只能短时近似悬停，无法稳定承受绳网动态载荷。当前使用：

```yaml
control_mode: lee_velocity
max_command_velocity: [0.75, 0.75, 0.75]
max_command_yaw_rate: 0.5
lee_load_compensation_z: 0.8
```

动作仍保持每机 4 维，MAPPO 接口简洁，但零动作现在表示由 Lee controller 保持编队，而不是关闭电机。

## 8. 当前课程学习

目标相对 episode 初始 net center 采样：

| 阶段 | 自动 frame 范围 | 目标范围 | 成功终止 |
|---|---:|---|---|
| 0 hover | 0–2M | XY ±0.15 m，Z 0–0.15 m | 关闭 |
| 1 lift | 2M–8M | XY ±0.25 m，Z 0.4–1.0 m | 关闭 |
| 2 approach | 8M–20M | XY ±0.75 m，Z 0.75–1.75 m | 关闭 |
| 3 capture | 20M+ | XY ±1.0 m，Z 1.5–2.5 m | 开启 |

建议先用：

```text
task.curriculum.manual_stage=0
```

锁定单阶段，根据视频和数值指标人工验收，再进入下一阶段。完整晋级标准见：

```text
quality_reports/netcapture_training_curriculum.md
```

checkpoint 会保存 `_training_frames`，resume 后课程按绝对 frames 恢复；`total_frames` 仍表示绝对训练目标，不是“再增加多少 frames”。

## 9. 训练和录像流程与其他 OmniDrones 场景的关系

高层流程现在与其他场景一致：

```text
rollout → policy update → periodic evaluate → wandb.Video → continue training
```

差异在环境内部，而不是另起了一套训练器：

- 使用专用 `mappo_netcapture` 配置；
- policy 输出高层 Lee velocity command；
- reset 管理 5 棵 articulation，而不是逐个写 164 个刚体；
- evaluate 前预热 RTX，RenderCallback 跳过已知的第 0 帧 Hydra 初始化伪影；
- 训练每批把绝对 frames 同步给 curriculum；
- 日志增加 ETA、动作/旋翼、连接误差、奖励分项和课程阶段。

旧 `NetCapture` 仍不建议同进程录像；新 `NetCaptureCloth` 已经可以使用通用 `train.py evaluate()`。

## 10. 关键验证结果

| 验证 | 结果 |
|---|---|
| 1 env，100 reset + 600 control steps | 通过；无 NaN；连接保持毫米到厘米级 |
| 32 env 无渲染场景压力测试 | 通过；无 OOM/NaN |
| 32 env MAPPO 30 batches（旧 NaN 修复后） | 通过 61,440 frames，越过原 14,336 failure point |
| Lee 闭环 180 步扫描 | drone 保持约 4.15–4.20 m，系统没有自由坠落 |
| 修正 setpoint 后 1 env、128-step 训练 smoke | episode 127/128；net height 2.94 m；无 safety failure |
| 4 env 同进程 RTX evaluate | 通过；Isaac RTX 视频与 tensor 物理形态一致 |
| `record_video=false/true` 确定性 A/B | 六项核心评估指标全精度一致 |
| 纯 Torch reward contract | 通过；坠落 episode 回报为负 |

常用测试：

```bash
python scripts/test/test_netcapture_learning_contract.py
```

```bash
DISPLAY="" python scripts/test/test_net_capture_cloth_scene.py \
  --envs 1 --resets 100 --steps 600 --no-video
```

RTX 测试：

```bash
DISPLAY="" python scripts/test/test_net_capture_cloth_scene.py \
  --envs 4 --resets 3 --steps 600 \
  --width 640 --height 368 \
  --allow-root-sync-warning
```

## 11. 已知限制

1. `NetCaptureCloth` 当前是 articulation-tree fallback，不是真正的 particle cloth。
2. 25 条网闭环边和 4 个绳网角点连接使用有限力 GPU spring-damper，不是硬约束。
3. net node collision 和 ground collision 当前关闭；捕获阶段的真实目标接触/包覆尚未完成验收。
4. Isaac Sim 4.1 第一次动态 RTX 帧会对每个 articulation root 输出一次 `eENABLE_DIRECT_GPU_API` root pose 同步 warning：1 env 约 5 条、4 env 约 20 条。它不会在后续 reset/evaluate 重复，且无 `PxRigidDynamic` 回退、CUDA crash 或数值差异。
5. 12 GB 单卡不应同时运行两个大型 Isaac 进程；新任务优先使用同进程周期 evaluate。
6. 旧 checkpoint 只可用于旧任务回归；不要加载到当前新动作/观测语义后继续训练。

## 12. 关键文件

| 文件 | 作用 |
|---|---|
| `omni_drones/envs/net_capture/net_capture_cloth.py` | 当前任务、Lee command、reset、observation/reward/stats |
| `omni_drones/envs/net_capture/tree_utils.py` | 5 棵 articulation、虚拟边和绳端 GPU coupling |
| `omni_drones/envs/net_capture/flight_reward.py` | `flight_v2` 纯 Torch reward |
| `cfg/task/NetCapture/NetCaptureCloth.yaml` | 当前物理、奖励、安全和 curriculum 参数 |
| `cfg/algo/mappo_netcapture.yaml` | NetCapture 专用共享 actor 和有界动作配置 |
| `omni_drones/learning/ppo/mappo.py` | tanh Normal、有限性检查、动作诊断 |
| `scripts/train.py` | checkpoint、周期 evaluate/RTX、resume frames、ETA |
| `scripts/train.yaml` | 实际训练主配置及默认 interval |
| `scripts/test/test_net_capture_cloth_scene.py` | GPU 物理/reset/RTX 回归测试 |
| `scripts/test/test_netcapture_learning_contract.py` | 不启动 Isaac 的奖励/动作学习契约测试 |
| `quality_reports/netcapture_training_curriculum.md` | 分阶段训练与晋级标准 |

旧任务及双进程回放相关入口仍保留：

- `omni_drones/envs/net_capture/net_capture.py`
- `scripts/eval_netcapture_checkpoint.py`
- `scripts/render_netcapture_trace_isaac.py`
- `scripts/generate_netcapture_isaac_video.py`

## 13. 重大提交

```text
09a8799 feat: teach NetCapture stable staged flight
a990220 feat: stabilize NetCapture training and RTX evaluation
88dd68a fix: keep NetCapture RTX replay render-only
efe71fa fix: attach NetCapture ropes at physical endpoints
9af4f23 fix: stabilize NetCapture GPU physics and checkpoint replay
de3b860 refactor: restructure NetCapture scene to align with TransportHover pattern
```

## 14. 新对话建议从哪里继续

1. 先运行第 3.1 节的 4-env 短命令，确认第一段离线 MP4 正常落盘。
2. 再锁定 `manual_stage=0` 做 32-env 短训练，只判断是否稳定 hover、是否存在 safety failure、连接残差是否上升。
3. 重点监控：
   - `train/eval stats.net_height`
   - `net_target_dist`
   - `episode_len`
   - `failure` / `safety_failure`
   - `attachment_error` / `virtual_edge_error`
   - `action/saturation_fraction`
   - `rotor_command_saturation`
   - reward distance/progress 分项
   - `curriculum_stage`
4. stage 0 没通过前，不自动进入完整 100M 课程训练，也不继续大改物理架构。

当前最优先的问题不是再次重构，而是用小规模、短间隔、可观察的实验确认：训练内录像确实触发，stage 0 的闭环悬停和奖励趋势确实正确。

## 15. 2026-08-17 训练记录：`attachment_error` 高比例安全终止

从 `checkpoint_9216000.pt` 恢复的短跑在 `9,420,800` 帧正常结束并保存了
`checkpoint_final.pt`，但评估阶段出现了较高比例的安全终止：

```text
success=0.281  fail=0.000  safety_failure=0.719
attachment_error（平滑统计）=0.113
virtual_edge_error（平滑统计）=0.039
episode_len≈142 steps
```

安全终止日志明确给出：

```text
reasons={'attachment_error': 1}
```

这表示至少一个环境的瞬时最大连接误差超过了
`safety.max_attachment_error`，而不是平均连接误差超过阈值。当前统计中的
`attachment_error`/`virtual_edge_error` 是聚合或平滑值，不能替代安全判定所使用的
`amax`。因此应同时记录触发终止时的 `attachment_error_max`、
`virtual_edge_error_max`、环境编号、reset 后步数以及无人机/网节点速度，区分
reset 瞬态失配和控制过程中逐渐发散两种情况。

在上述诊断完成前，不建议仅通过永久放宽安全阈值来继续长训练；应先验证 reset
恢复状态、绳端/网角耦合以及起飞初期的 Lee 控制指令是否引入连接残差。该运行的
`checkpoint_9216000.pt` 可作为候选基线保留，`checkpoint_final.pt` 不应在未完成
安全终止诊断前直接用于大规模续训。
