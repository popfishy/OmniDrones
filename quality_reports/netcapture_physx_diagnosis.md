# NetCapture 多无人机绳网强化学习环境：目标、故障诊断与最终方案

**项目基线**：OmniDrones

**仿真平台**：NVIDIA Isaac Sim 4.1.0 / PhysX 5 / Direct GPU pipeline

**任务名称**：NetCapture

**报告状态**：2026-07-20。旧刚体基线的双进程回放链路保留；新 `NetCaptureCloth` articulation-tree 后端已通过 reset、32 环境训练、训练内周期评估和原生 Isaac RTX 录像验收。

## 1. 项目目标

NetCapture 的目标是在 OmniDrones 基线上构建一个多无人机柔性绳网协同捕获强化学习环境：

- 4 架 Hummingbird 四旋翼无人机分别连接绳网的四个角。
- 每架无人机通过一根离散刚体绳索连接绳网。
- 4 架无人机通过协同控制携带柔性绳网飞行。
- 策略需要控制绳网中心、姿态和覆盖方向接近目标，最终扩展为动态目标捕获任务。
- 使用 MAPPO 等多智能体强化学习算法训练策略。
- 支持 GPU PhysX、并行环境、无头训练、checkpoint 保存、定量评估和视频观察。

旧回归基线的主要物理参数如下；新 articulation-tree 参数和拓扑见 13.4、13.8：

| 组件 | 当前配置 |
|---|---|
| 无人机 | 4 × Hummingbird |
| 绳网 | `6 × 6` 节点，间距 `0.25 m` |
| 绳索 | 4 根，每根 12 个 Capsule 刚体段 |
| 绳段参数 | `link_length=0.1 m`，`radius=0.02 m` |
| 绳网连接 | 节点、边 Capsule 和 D6 joints 组成的二维循环约束图 |
| 仿真步长 | `dt=0.016 s`，`substeps=1` |
| 物理后端 | PhysX GPU dynamics / GPU tensor pipeline |
| 默认任务环境数 | 4，可通过 Hydra 覆盖 |

## 2. 旧 `NetCapture` 回归基线场景结构

这是最初跑通训练和双进程 RTX 回放的 164 刚体版本，目前作为回归基线保留。绳网包含大量闭环，不能直接构造成 PhysX reduced-coordinate articulation，因此该版本将整个系统组织为同一个环境层级下的普通刚体/D6 约束图：

```text
/World/envs/env_i/Group_0
├── hummingbird_0
│   └── base_link
├── hummingbird_1
├── hummingbird_2
├── hummingbird_3
├── rope_0
│   ├── seg_0
│   ├── ...
│   └── seg_11
├── rope_1 ... rope_3
└── net
    ├── node_0_0 ... node_5_5
    ├── edge_h_*
    └── edge_v_*
```

关键设计选择：

1. 无人机、绳索和绳网全部位于 `Group_0` 内，避免跨层级约束。
2. 移除无人机 USD 的 `ArticulationRootAPI`，整个系统统一使用普通刚体和 D6 joints。
3. 无人机、rotor、绳段、绳网节点和边都通过 `RigidPrimView` 访问 GPU PhysX tensor。
4. 网格闭环保留为普通 D6 图，不尝试强行转换为 articulation tree。
5. 绳索内部关节锁定平移和扭转，允许两个摆动自由度。

## 3. 最初观察到的问题

### 3.1 GUI 正常，但无头训练中的系统静止或异常

单独导出 USD 后，在 Isaac Sim GUI 中点击 Play，四架无人机、绳索和绳网能够在重力作用下正常下落；但从 `train.py` 启动无头训练时，早期录制的视频中系统看起来保持静止，部分版本还出现过断绳、reset 后状态不更新或 Direct GPU API 警告。

这说明问题不只是 USD 几何搭建，还涉及：

- Isaac Sim Kit experience 的启动方式；
- GPU tensor view 生命周期；
- RL episode reset 对大量相互约束刚体的写入顺序；
- Replicator/viewport 与 Direct GPU PhysX 的兼容性。

### 3.2 被误判为“绳索塌缩”的四元数

旧 Stage 5 测试曾报告所有绳段在 `sim.reset()` 后塌缩到 `(0.71, 0, 0.71)` 一类坐标，因此一度怀疑复杂 D6 图超过了 GPU PhysX 初始化求解能力。

真实原因是 `RigidPrimView.get_world_poses()` 返回：

```python
positions, orientations = view.get_world_poses()
```

旧脚本却写成：

```python
_, rope_pos = view.get_world_poses()
```

所谓 `(0.71, 0, 0.71)` 实际是绕 Y 轴约 90° 的单位四元数分量，不是世界坐标。这个读数错误导致大量后续试验建立在错误现象上。

### 3.3 Direct GPU 模式下出现非法 CPU PhysX API

训练和 reset 过程中曾出现：

```text
PxRigidDynamic::setGlobalPose() is not allowed while simulation is running
PxRigidDynamic::setLinearVelocity() ...
PxRigidDynamic::setAngularVelocity() ...
```

本质上是 GPU tensor handle 失效后，自定义 view 回退到 USD/CPU 写入路径。在 Direct GPU 模式下，运行时通过 USD 属性修改刚体 pose/velocity 会触发非法 API，导致 reset 不可靠、视频状态静止或物理状态与 USD 不一致。

### 3.4 端点全锁 D6 造成过约束

早期 drone↔rope 和 rope↔net 端点使用 FixedJoint 或完全锁定旋转的 D6。竖直绳段和无人机/球形网节点被迫共享关节姿态，使端点附近的内部关节在初始化时产生很大残差。

最终确认端点应该是“点连接”：

- 锁定 `transX/transY/transZ`；
- 锁定 `rotX`，抑制绳段扭转；
- `rotY/rotZ` 允许摆动并带有限位/drive。

### 3.5 RL reset 没有完整恢复约束系统

NetCapture 不是只重置 4 个无人机，还需要同步重置：

- drone base links；
- rotors；
- 36 个 net nodes；
- 60 个 net edge rigid bodies；
- 48 个 rope segments；
- 所有 body 的 position、orientation、linear velocity 和 angular velocity。

早期 reset 存在以下问题：

- 多环境 offset 广播维度错误；
- 只恢复部分 position，没有恢复 net/rope orientation；
- target visual 缺少预定义 `xformOp:orient`；
- target heading 初始为零；
- 写入约束刚体状态后立即读取 observation，没有让 PhysX 完成一次约束结算。

### 3.6 绳索实际上绑在无人机中心

训练物理稳定后，视频仍显示绳索穿过无人机。审核 USD joint 后发现 drone↔`seg_0` 和 net corner↔`seg_11` 的 `localPos0/localPos1` 全部为零。

约束没有断开，但约束的是刚体中心：

- `seg_0` 中心与无人机中心重合；
- Capsule 一半位于无人机上方，一半位于下方；
- 因此视频中看起来像绳索穿过无人机。

### 3.7 旧 164-body 后端的训练进程内录像会破坏 GPU 物理视图

OmniDrones 原始训练流程使用同一个环境执行评估，并通过 Replicator viewport 录制视频。其他简单任务可以使用该路径，但 NetCapture 包含大量自定义 `RigidPrimView` 和密集 D6 图。

在 Isaac Sim 4.1 中，如果训练进程启动或切换 viewport/Replicator：

- 会加载完整渲染/Hydra/scene-query 栈；
- 可能触发 timeline 或 Fabric/PhysX 同步；
- 可能使现有 Direct GPU tensor views 失效；
- 随后 reset 又会触发 CPU/裸 USD 物理写入。

因此旧 `task=NetCapture/NetCapture` 不能可靠地在当前训练 Kit 生命周期中直接开启 `record_video=true`。后续对照证明这不是“Replicator 对所有复杂任务都不可用”，而是渲染同步与旧任务逐个重置 164 个独立刚体的状态所有权冲突；新的 articulation-tree 后端已经能够安全使用同进程 `evaluate()`，详见第 13 节。

### 3.8 独立 RTX 回放最初仍然错位

两阶段评估建立后，RTX 视频第 48 帧仍出现绳索伸到无人机上方。但同一物理 trace 显示：

- 4 架无人机均正立；
- 首段绳索和全部 rope segments 都在无人机下方；
- 顶部锚点误差约 `10⁻⁷ m`。

根因是 RTX 回放引用了完整 Hummingbird USD，同时把其中的 Articulation、RigidBody、Collision 和 rotor joints 带入渲染场景。Replicator 又初始化了一套 PhysX 场景并接管无人机变换，而绳索/绳网仍严格按 trace pose 渲染，造成两套变换所有权冲突。

## 4. 尝试过但没有解决根因的方向

| 尝试 | 结果或原因 |
|---|---|
| FixedJoint 改为完全锁定 D6 | 消除部分警告，但增加端点姿态过约束 |
| 删除 rope 父节点 `RotateXYZ(0,90,0)` | 没有解决 GPU view/reset 问题 |
| 强制所有 `localPos=(0,0,0)` | 只改变错误约束的作用点 |
| `enableStabilization=False` | 不能修复 tensor handle 或错误 reset 路径 |
| PBD particle rope | 对当前多机绳网任务过于脆弱，控制和碰撞稳定性不足 |
| CPU physics | 自定义 view 和设备路径不兼容，且训练性能不可接受 |
| `Sdf.CopySpec`、reference、预构建 USD | 没有解决运行时 GPU tensor/Kit 生命周期问题，部分方案导致物理不生效或崩溃 |
| 单纯提高全局 substeps | 成本高，而且不能修复错误 API 和错误 joint geometry |

这些试验并非完全无价值，但最终证明问题由多个独立层次叠加，而不是单一的“PhysX 无法求解 112 个关节”。

## 5. 旧刚体回归基线的稳定方案

### 5.1 使用适合循环绳网的普通刚体约束图

- 保留二维网格闭环。
- 不把整个系统构造成 reduced-coordinate articulation。
- 无人机移入 `Group_0`，消除跨层级 D6。
- 无人机使用 `RigidPrimView` 施加力和读取状态。
- NetCapture 内所有刚体设置局部 solver budget：position iterations `8`、velocity iterations `2`。

### 5.2 保证 CUDA 场景始终走 GPU tensor API

`omni_drones/views/__init__.py` 中的自定义 `RigidPrimView`：

- 初始化时复用 `SimulationContext` 的共享 physics simulation view；
- 每次 pose/velocity 访问前检查 tensor view；
- CUDA 场景中如果 handle 失效，重建 tensor view；
- CUDA 运行时不允许静默回退到 USD/CPU pose 写入。

同时在 `cfg/base/sim_base.yaml` 中保持：

```yaml
use_flatcache: false
use_gpu_pipeline: true
use_gpu: true
device: cuda:0
```

### 5.3 使用真正的无头 Kit experience

`init_simulation_app()` 根据配置选择：

- `headless=true, record_video=false`：`omni.isaac.sim.python.gym.headless.kit`；
- 需要渲染时才加载完整 rendering Gym experience；
- `train.py` 仅在 `DISPLAY` 非空时初始化 X11。

NetCapture 正式训练应显式使用：

```text
headless=true record_video=false
```

注意：仓库通用 `cfg/train.yaml` 仍面向所有任务，当前默认值不是 NetCapture 的安全训练配置，命令行必须覆盖。

### 5.4 完整、同构地重置整个系统

每次 `_reset_idx(env_ids)`：

1. 采样 target 和整套系统的统一随机 offset。
2. 重置 drone base links 的 pose/velocity。
3. 重置 rotors 的 pose/velocity。
4. 重置 net nodes 的 pose/orientation/velocity。
5. 重置 net edge bodies 的 pose/orientation/velocity。
6. 重置 rope segments 的 pose/orientation/velocity。
7. 更新 target 和 heading visual。
8. 在 `IsaacEnv._reset()` 中执行一次 `sim.step(render=False)`，让 GPU PhysX 结算约束后再读取 observation。

统一 offset 的原则很重要：不能只移动无人机或网的一部分，否则 reset 瞬间会人为制造巨大的 D6 残差。

### 5.5 正确设计绳索自由度

内部绳段和两个端点都采用 D6 point attachment：

```text
transX/transY/transZ: locked
rotX: locked
rotY/rotZ: limited, spring drive
```

该方案允许绳索弯曲，又避免完全自由扭转和端点姿态全锁。

### 5.6 将关节锚点放到真实胶囊端点

当前绳段：

```text
link_length = 0.1 m
capsule height = link_length / 2 = 0.05 m
radius = 0.02 m
physical tip offset = height/2 + radius = 0.045 m
centre spacing = 0.75 × link_length = 0.075 m
```

12 段绳索的挂点到挂点跨度：

```text
(12 - 1) × 0.075 + 2 × 0.045 = 0.915 m
```

Hummingbird 可见机身最低点约为 `z=-0.0555 m`，当前无人机局部挂点为：

```yaml
drone_attachment_offset: [0.0, 0.0, -0.06]
```

最终 joint anchor：

```text
drone base_link:  (0, 0, -0.06)
rope seg_0:       (-0.045, 0, 0)
net corner:       (0, 0, 0)
rope seg_11:      (+0.045, 0, 0)
```

同时修复 `create_rope(enable_collision=...)`：此前只读取属性，没有调用 `.Set()`；现在参数会真实写入 `physics:collisionEnabled`。为控制 GPU 约束规模，NetCapture 当前仍关闭 rope segment collision。

### 5.7 简化并修正 RL 状态

当前每架无人机的观测主要包含：

- 自身状态与身份编码；
- 其他无人机相对位置/状态；
- drone→net centre 相对位置；
- net centre velocity；
- net normal；
- drone→target 相对位置；
- 固定向上的 target heading。

集中式 critic 使用所有无人机状态、绳网状态和目标状态。该设计避免直接把全部 36 个节点和 48 个绳段状态塞入策略，同时保留任务所需的整体绳网信息。

### 5.8 将 checkpoint 物理评估和 RTX 渲染分成两个 Isaac Sim 进程

最终视频链路为：

```text
checkpoint
   │
   ▼
Isaac Sim 进程 A
Direct-GPU PhysX + NetCapture + deterministic policy rollout
record drone/rope/net/target poses
   │
   ▼
NPZ trace + JSON metrics
   │
   ▼
Isaac Sim 进程 B
render-only USD stage + RTX/Replicator
replay exact recorded poses
   │
   ▼
MP4
```

进程 A 不创建 viewport，保证真实 NetCapture GPU 物理和 tensor views 稳定。进程 B 不重新求解任务物理，只负责用 Isaac Sim RTX 渲染进程 A 记录的真实轨迹。

### 5.9 将 RTX 中的无人机引用转换为纯视觉资产

`render_netcapture_trace_isaac.py` 在引用 Hummingbird USD 后：

- 移除 `ArticulationRootAPI`；
- 移除 USD/PhysX RigidBody、Collision、Mass API；
- 禁用 rotor physics joints；
- 只保留 Xform、Mesh 和 Material。

正式验证中，4 架无人机共移除 68 个 physics APIs，禁用 16 个 joints。修复后日志不再出现：

```text
Detected an articulation at /World/Drones/Drone_0/Model
```

## 6. 验证结果

| 测试 | 最终结果 |
|---|---|
| Python 静态检查 | 相关环境、测试和回放脚本全部通过 `py_compile` |
| 1 env，post-reset | 4/4 绳索真实端点和内部锚点初始误差约为零 |
| 1 env，自由落体 150 步 | 全部连接保持；内部最大残差约 `1.1 mm`，网端约 `0.3 mm` |
| 4 env，post-reset | 16/16 绳索通过；192 个绳段位置正确且唯一 |
| 4 env，自由落体 150 步 | 无克隆错位、塌缩或断开 |
| MAPPO 冒烟训练 | 4 env、256 frames、rollout、policy update、final eval、checkpoint 全部完成，约 `545 FPS` |
| 旧 checkpoint 兼容性 | `checkpoint_77056.pt` 能加载并驱动新物理场景 |
| 旧 checkpoint 锚点指标 | drone 端最大 `0.058 mm`；net 端最大 `15.1 mm`；内部最大 `44.0 mm` |
| 场景运动检测 | net 最大位移约 `2.96 m`，drone 最大位移约 `3.80 m`，不是静止视频 |
| RTX 第 48 帧 | 纯视觉无人机修复后，上方错误橙色绳段消失 |

最终相关提交：

- `9af4f23 fix: stabilize NetCapture GPU physics and checkpoint replay`
- `efe71fa fix: attach NetCapture ropes at physical endpoints`
- `88dd68a fix: keep NetCapture RTX replay render-only`

## 7. 旧 `NetCapture` 的推荐训练方式

旧 164-body/D6 回归任务仍应在 `scripts/` 目录以无渲染方式运行：

```bash
python train.py \
  algo=mappo \
  task=NetCapture/NetCapture \
  headless=true \
  record_video=false \
  wandb.mode=offline \
  total_frames=100000000 \
  save_interval=500 \
  eval_interval=100
```

说明：

- `save_interval` 和 `eval_interval` 当前以训练 iteration/batch 为单位，不是直接以 environment frames 为单位。
- checkpoint 文件名使用保存时的 `collector._frames`。
- `eval_interval>0` 时，当前 `train.py` 可以在训练进程中运行无视频评估并记录 reward、net-target distance、net height、uprightness 等指标。
- 对旧 `task=NetCapture/NetCapture`，`record_video` 必须保持 `false`；新 `NetCaptureCloth` 不受此限制。
- 正式大规模训练前应根据显存逐步提高 `task.env.num_envs`，不要直接照搬其他简单任务的并行规模。

## 8. 从 checkpoint 生成真实 Isaac Sim RTX 视频

推荐命令：

```bash
python scripts/generate_netcapture_isaac_video.py \
  --checkpoint /absolute/path/to/checkpoint_XXXX.pt \
  --max-steps 600 \
  --name checkpoint_XXXX_seed0 \
  --width 1280 \
  --height 720 \
  --stride 2
```

输出目录默认为：

```text
outputs/netcapture_eval/
├── checkpoint_XXXX_seed0.npz
├── checkpoint_XXXX_seed0.json
└── checkpoint_XXXX_seed0_isaac.mp4
```

这不是 matplotlib 模拟视频：

- 轨迹由 Isaac Sim Direct-GPU PhysX 中的真实 NetCapture 场景产生；
- 最终像素由另一个 Isaac Sim RTX/Replicator 进程产生；
- 渲染阶段不会重新计算动力学，而是精确重放已经记录的刚体 pose。

因此它是“真实 Isaac PhysX 轨迹的 Isaac RTX 离线回放”，但不是 PhysX 和 RTX 在同一个 Kit 进程中的实时同步录像。

## 9. 旧 `NetCapture` 如何在训练过程中自动得到中间 checkpoint 视频

### 9.1 结论

可以。旧刚体任务的限制只是不能在它自己的训练 Isaac Sim 进程内直接开启 viewport/Replicator；并不意味着必须等整个训练结束后才能生成视频。新 articulation-tree 任务已经可以直接在训练进程内生成原生 RTX 视频，见 13.6 和 13.9。

正确做法是让训练进程和视频评估进程相互隔离：

```text
训练进程
  ├── 持续 rollout / update
  ├── 定期保存原子 checkpoint
  └── 把 checkpoint 路径放入评估队列
                │
                ▼
独立评估 worker
  ├── checkpoint → Direct-GPU PhysX trace
  ├── trace → Isaac RTX MP4
  ├── 保存 JSON 指标
  └── 可选上传 W&B 视频
```

从使用体验上看，训练仍在进行，而每隔若干 checkpoint 会自动出现一段中间策略视频。

### 9.2 推荐实现方式

建议增加一个独立的 checkpoint watcher/evaluator，而不是把视频逻辑重新塞回 `train.py.evaluate()`：

1. `train.py` 按 `save_interval` 保存 checkpoint。
2. 保存时先写临时文件，再通过 `os.replace()` 原子发布，防止 evaluator 读到半写入文件。
3. watcher 监控 run directory 中的新 `checkpoint_*.pt`。
4. watcher 调用 `generate_netcapture_isaac_video.py`。
5. 同一时刻最多运行一个评估任务；如果积压多个 checkpoint，只评估最新一个。
6. 视频完成后写入 MP4/JSON，并可由训练进程或 watcher 上传到同一个 W&B run。

建议的频率分层：

- 高频：训练日志中的 reward、net-target distance、episode length 等纯数值指标；
- 中频：无渲染 deterministic checkpoint evaluation；
- 低频：完整 PhysX trace + Isaac RTX 视频。

不需要为每个 checkpoint 都生成视频。通常每隔数十万到数百万 environment frames 生成一次，配合连续数值曲线，已经足以判断奖励函数和策略方向是否正确。

### 9.3 单 GPU 的资源限制

独立 worker 可以与训练并行，但两个 Isaac Sim 进程会同时占用 GPU。当前测试机器为 12 GB RTX 4070 Ti，因此需要控制：

- 评估只使用 1 个环境；
- 视频分辨率先使用 `640×368` 或 `960×540`；
- `rt_subframes=1`；
- 同时只允许一个评估 worker；
- 显存不足时跳过该次视频，不影响主训练 checkpoint；
- 大规模并行训练时降低视频频率。

如果有第二张 GPU，最理想的方案是训练和 evaluator 分别绑定不同 GPU。若只有一张 GPU 且两个 Isaac Sim 进程无法稳定共存，最可靠的替代方案是外部 supervisor：将训练分成较长的 frame chunk，在 chunk 之间关闭训练 Kit、生成视频，再从 checkpoint 继续训练。该方案有启动开销，但不会共享 GPU/Kit 生命周期。

### 9.4 为什么旧刚体任务仍不建议恢复同进程实时视频

同进程实时视频理论上最直接，但在当前 Isaac Sim 4.1 + 旧 NetCapture 密集 D6 + 自定义 GPU views 组合下已经实测会导致：

- tensor view 失效；
- CPU/USD API 非法写入；
- reset 状态不一致；
- 训练视频静止或物理崩溃。

因此旧任务应优先保证训练物理正确，再通过独立进程自动产出视频。两阶段方案不是伪造运动；它隔离的是 Kit/渲染生命周期，使用的仍然是真实 Isaac PhysX 轨迹。新任务通过改变 reset 所有权和物理拓扑消除了这项工程限制，而不是通过隐藏或忽略旧任务的非法逐刚体写入。

## 10. 当前仍需注意的限制

1. `is_articulation=False` 后 rotor 推力物理正常，但旋翼视觉转动可能不完整。
2. rope segment collision 当前关闭；端点约束正确，但极端策略下仍应监控 rope/drone 几何穿透。
3. checkpoint 改变物理几何后，旧策略可用于兼容性测试，但正式效果应重新训练。
4. 不应再用刚体中心距离判断绳索是否断开；必须比较经过 quaternion 变换后的真实 local joint anchors。
5. 输出目录中可能同时存在旧视频和修复后视频，应使用包含明确 checkpoint、seed 和版本标识的文件名。

## 11. 关键文件索引

| 文件 | 作用 |
|---|---|
| `omni_drones/envs/net_capture/net_capture.py` | 环境、reset、观测、奖励和终止条件 |
| `omni_drones/envs/net_capture/utils.py` | Group 层级、无人机/绳索/绳网生成和 views |
| `omni_drones/utils/scene.py` | rope/net 几何和 D6 joint 构造 |
| `omni_drones/views/__init__.py` | CUDA `RigidPrimView` tensor 访问与 handle 重建 |
| `omni_drones/envs/isaac_env.py` | 仿真初始化、reset 结算和渲染开关 |
| `omni_drones/__init__.py` | headless/rendering Kit experience 选择 |
| `cfg/base/sim_base.yaml` | GPU PhysX 与 flatcache 配置 |
| `cfg/task/NetCapture/NetCapture.yaml` | NetCapture 物理与奖励参数 |
| `scripts/test_net_capture_scene.py` | 1/4 环境真实 joint anchor 回归测试 |
| `scripts/eval_netcapture_checkpoint.py` | checkpoint 的真实 GPU PhysX 评估和 trace/metrics 导出 |
| `scripts/render_netcapture_trace_isaac.py` | 纯视觉 Isaac RTX pose 回放 |
| `scripts/generate_netcapture_isaac_video.py` | 两阶段评估与 RTX 视频包装入口 |
| `omni_drones/envs/net_capture/net_capture_cloth.py` | 新任务入口、articulation reset、reward/observation 兼容层和延迟渲染同步 |
| `omni_drones/envs/net_capture/tree_utils.py` | 五 articulation 物理树、GPU 虚拟边/绳端耦合和 DebugDraw 网格 |
| `cfg/task/NetCapture/NetCaptureCloth.yaml` | particle 原型记录、tree fallback 参数和新任务配置 |
| `scripts/test_net_capture_cloth_scene.py` | 1/4/32 环境 reset、残差、有限状态、RTX 和 Kit 日志验收 |
| `scripts/train.py` | 周期性原生 RTX evaluate、checkpoint 保存和 `eval_only` checkpoint 评估 |

## 12. 最终结论

NetCapture 最初看似是“复杂约束图导致 GPU PhysX 绳索塌缩”，实际由多个独立问题叠加：测试读反 position/orientation、GPU tensor view 失效后错误回退、RL reset 不完整、端点 D6 过约束、关节锚点位于刚体中心、训练进程内 Replicator 破坏 Direct GPU 生命周期，以及 RTX 回放中无人机物理 API 再次接管变换。

旧基线通过统一 Group 层级、普通刚体/D6 图、严格 GPU tensor reset、真实胶囊端点挂接以及双 Isaac Sim 进程评估/渲染，已经实现：

- 多无人机绳网系统在 GPU PhysX 中正常运动；
- 多环境 reset 和 MAPPO 训练可运行；
- checkpoint 可以定量复现；
- Isaac RTX 视频与真实物理 trace 对齐；
- 中间 checkpoint 视频可以通过独立 evaluator 在训练期间自动生成。

后续的 `NetCaptureCloth` 实验进一步证明，训练内 RTX 失败并非 Replicator 的普遍限制。将状态所有权收敛到五棵 articulation、去掉逐刚体 reset 后，同一 `train.py evaluate()` 可以连续完成原生 PhysX + RTX 评估。第 13 节记录新后端的最终实现与 2026-07-20 实机验收；若与前文旧基线结论冲突，以第 13 节为准。

## 13. 2026-07-18 至 2026-07-20：训练进程内原生 RTX 录像重构

> 本节记录后续对照实验和 `NetCaptureCloth` 实验任务。对于新任务，本节结论取代 3.7、7 和 9.4 中“Replicator 必然破坏 NetCapture tensor view，因此只能双进程录像”的绝对表述。旧 `NetCapture` 的双进程 trace + RTX replay 仍然保留且仍是稳定回归后端。

### 13.1 新的对照证据：渲染不是唯一变量，reset 所有权才是核心差异

在完全相同的训练内 `evaluate()` 和 RTX/Replicator 录像路径下进行对照：

- `TransportHover` 在一次评估 reset 中只重置 articulation 根和关节；即使日志出现一次根 pose 相关警告，视频中的物理运动仍与 tensor 状态一致。
- 旧 `NetCapture` 每个环境包含 164 个由 `RigidPrimView` 独立拥有的动态刚体：4 个 drone base、16 个 rotor、36 个 net node、60 个 net edge capsule 和 48 个 rope segment。
- 旧任务在评估 reset 时逐个写入这 164 个刚体的 pose、linear velocity 和 angular velocity；日志中的非法 Direct-GPU 写入数量与刚体总数严格对应。
- `use_flatcache`/Fabric 开关、把 physics step 与 render 拆开、在 reset 后额外 settle 都不能改变这个一一对应关系。

因此更准确的结论是：

```text
RTX/Replicator 启用
        +
大量独立刚体在同一 reset 中重新争夺状态所有权
        ↓
USD/Fabric/PhysX Direct-GPU 同步冲突
        ↓
视频中的物理状态与 tensor rollout 分离
```

Replicator 本身并不会让所有 OmniDrones 任务失效；旧 NetCapture 的特殊失败来自其密集普通刚体图和逐刚体 reset。

### 13.2 保留旧任务，新增独立实验入口

旧任务没有被覆盖或改名：

```text
task=NetCapture/NetCapture       # 旧 164-body/D6 回归基线
task=NetCapture/NetCaptureCloth  # 新的 reset-owner 实验任务
```

两者保持相同的 action、observation、central observation、reward 和 stats 键名及维度。旧 MAPPO checkpoint 可以按结构加载到新任务，但由于动力学模型改变，只保证网络接口兼容，不保证旧策略效果等价。

### 13.3 particle cloth 原型及其明确失败边界

第一版按计划实现了以下原型：

- 6×6 `PhysxParticleClothAPI`/`PhysxAutoParticleClothAPI` 网格；
- `ClothPrimView` CUDA tensor positions/velocities；
- 四组 drone + 12 段 rope articulation；
- 四个 cloth corner 到 rope terminal rigid body 的 `PhysxPhysicsAttachment`；
- clone 后、首次 physics reset 前创建 attachment，避免复制自动烘焙数据。

逐层测试得到的结果不是“参数不合适”，而是 Isaac Sim 4.1/PhysX 5.1 的接口边界：

| attachment actor1 | 首次 parse 结果 |
|---|---|
| 普通独立动态刚体 | cloth 初态有限，角点误差约 1.2 mm |
| articulation link | 出现 stale attachment；cloth 粒子坐标被写到约 `4e4 m`，随后 NaN |

显式填写 `points0/points1`、不用 auto attachment cooking、延后到 clone 后创建，都不能修复 articulation-link 目标。把绳端刚体排除出 articulation 可以让 cloth 初态恢复，但随后必须再次逐刚体 reset 四个 anchor，重新引入训练录像要消除的状态所有权问题。把 net articulation 和四个 tether articulation 用外部 D6/Fixed constraint 连接也在首个物理步产生约 1 m 的端点分离。

该结果满足预定回退条件，所以当前实验入口没有继续启用 particle cloth。配置中的 `cloth` 参数组保留为原型记录，不参与当前 fallback backend 的动力学计算。

### 13.4 已启用的 fallback：五 articulation 生成树与 GPU 弹簧耦合

`NetCaptureCloth.yaml` 当前显式设置：

```yaml
backend: articulation_tree
```

物理拓扑如下：

```text
net articulation（物理根为 node_0_0）
└── 36 个 net node links
    ├── 30 条 horizontal D6 joints
    └── 5 条 first-column vertical D6 joints

4 个同构 tether articulations（物理根均为 rope seg_11）
├── seg_11 ─ ... ─ seg_0 ─ drone 0
├── seg_11 ─ ... ─ seg_0 ─ drone 1
├── seg_11 ─ ... ─ seg_0 ─ drone 2
└── seg_11 ─ ... ─ seg_0 ─ drone 3

4 组 net corner ↔ seg_11 endpoint
└── 每步施加等大反向 GPU spring-damper force

其余 25 条 vertical loop edges
└── 每个 physics step 施加等大反向 GPU spring-damper force
```

与旧网格不同，35 条实体生成树边直接用 node-to-node D6 连接，不再为每条边增加一个独立刚体 capsule。这样：

- 网格 body graph 无环，PhysX 可以创建 reduced-coordinate articulation；
- 去掉 35 个 edge rigid bodies，显著降低 link 数和碰撞/惯量病态程度；
- 四个 tether 使用同构 D6 名称，能够由一个 homogeneous `ArticulationView` 批量访问；
- 闭环刚度由 25 组 CUDA tensor spring-damper force 恢复，不重新引入物理约束环；
- rope/net 耦合改为四组双向 GPU spring-damper；这是因为 cloth attachment 和 cross-articulation D6/Fixed constraint 均已实测失败；
- RTX 中的完整 60 边网格由 Isaac `DebugDraw` 直接根据 node tensor 绘制；每帧先同步 60 对端点，再执行一次纯 render，不修改运行中的 USD stage，也不参与 PhysX。

### 13.5 reset 路径

新任务每次 episode reset 只写：

1. 四个 `seg_11` tether root pose/velocity；
2. 一个 `node_0_0` net root pose/velocity；
3. net joint positions/velocities，以及 tether joint velocities；
4. visual-only target 和 heading marker；
5. 一次 `render=False` 的约束 settle step。

tether 不写 D6 joint positions。对导入的 D6 swing coordinates 写回全零会重新展开绳链，不能恢复 authored link transforms；以 `seg_11` 为物理根移动整棵 tether tree、并清零 joint velocities，可以保持 rope 当前构型且让绳端精确落在新 reset 位置。net articulation 的 root 必须放在真实刚体 `node_0_0` 上，不能放在非刚体 net Xform 上，否则 root tensor 写回会产生固定坐标偏移。

不再调用 net node、net edge、rope segment、rotor 的 `RigidPrimView.set_world_poses()` 或 `set_velocities()`。这些 view 只用于读取状态、施加力和诊断。

### 13.6 训练内原生录像路径

新任务继续使用现有 `scripts/train.py:evaluate()`：

```bash
cd /home/yjq/OmniDrones/scripts
python train.py \
  algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  headless=true \
  record_video=true \
  eval_interval=100 \
  save_interval=100
```

评估时：

1. `base_env.enable_render(True)`；
2. 同一 checkpoint policy 在同一 Isaac PhysX 场景 rollout；
3. 每个物理步后从 36 个 node tensor 更新 DebugDraw 的 60 条网边；
4. 额外执行一次纯 render，使 RenderCallback 获取的帧与当前 tensor state 对齐；
5. `wandb.Video` 直接接收 Isaac RTX 帧。

这条路径不是 trace replay，也不是 matplotlib 模拟视频。PhysX、策略、tensor observation 和 RTX 位于同一评估进程和同一时间线上。

### 13.7 回归工具与验收命令

新增 `scripts/test_net_capture_cloth_scene.py`，可同时检查：

- articulation、node、实体/虚拟 edge 数量；
- 连续 reset 后 NaN；
- 每个 physics step 的四个真实 rope bottom endpoint 到 net corner 距离；
- 每个 physics step 的 25 个虚拟边长度误差；
- net、rope、tether root 和 drone tensor 的逐步有限性；
- 600 个 control step、按无人机高度 `<0.2 m` 自动 reset 的多 episode 连续有限状态和约束残差；默认保留可视地面但统一关闭物理地面碰撞，可用 `--no-auto-reset` 执行持续自由落体压力测试，也可用 `--enable-ground-collision` 和 `--enable-node-collision` 复现实验中失败的差分/同步触地路径；
- Kit 日志中是否出现 `eENABLE_DIRECT_GPU_API`、非法 pose 或 velocity 写入。

完整单环境验收：

```bash
DISPLAY="" python scripts/test_net_capture_cloth_scene.py \
  --envs 1 \
  --resets 100 \
  --steps 600 \
  --no-video
```

四环境 RTX 验收：

```bash
DISPLAY="" python scripts/test_net_capture_cloth_scene.py \
  --envs 4 \
  --resets 3 \
  --steps 600 \
  --width 640 \
  --height 368 \
  --allow-root-sync-warning
```

旧两进程工具不删除：它用于旧 `NetCapture` 的稳定视频后端，也用于比较新旧拓扑在同一 checkpoint/seed 下的轨迹差异。

### 13.8 2026-07-20 GPU 实机验收结果

重启 GPU driver 后，在 RTX 4070 Ti 12 GB、driver `535.146.02` 上完成了计划中的主要验收。最终 tree 参数为：

```yaml
tree:
  virtual_edge_stiffness: 4.0
  virtual_edge_damping: 0.2
  virtual_edge_max_force: 0.5
  attachment_stiffness: 20.0
  attachment_damping: 0.5
  attachment_max_force: 2.0
  node_collision: false
  ground_collision: false
```

`ground_collision=false` 不只是不给新 API，而是显式调用 `GeometryPrim.set_collision_enabled(False)`，因为默认地面 USD 已经 authored `CollisionAPI`。地面仍在 RTX 画面中可见；有效 episode 在任一无人机高度低于 `0.2 m` 时终止并 reset。持续数百米自由落体或完整地面冲击属于差分压力试验，不是当前 RL episode 的有效状态域。

| 验收项 | 实测结果 |
|---|---|
| 1 env，连续 100 次 reset + 600 control steps | 通过；11 次 episode auto-reset；最大绳端残差 `5.06 mm`，最大虚拟边残差 `14.14 mm` |
| 4 env，600 步原生 RTX | 通过；16 个 tether articulations、144 个 net nodes；11 次 auto-reset；最终交付视频对应最大绳端残差 `3.90 mm`，最大虚拟边残差 `10.54 mm` |
| 4 env RTX 视频文件 | H.264，`640×368`，600 帧，20 秒；抽帧确认四套网格、绳索和目标均来自实时 Isaac RTX |
| 32 env 无渲染场景压力测试 | 通过；128 个 tether articulations、1152 个 nodes；无 OOM/NaN；最大绳端残差 `3.75 mm`，最大虚拟边残差 `10.55 mm` |
| 32 env 真实 MAPPO 短训练 | 通过；4096 frames、2 次 policy update、3 个 checkpoint、最终 600 步 evaluate；rollout 约 `1118–1385 FPS` |
| 训练内周期录像 | 通过；同一进程连续 3 次“训练→RTX evaluate→继续训练”，另有 1 次 final evaluate，共落盘 4 个 MP4 和 4 个 checkpoint |
| 周期录像规格 | 每段 H.264 `640×368`、301 帧、约 9.632 秒 |
| 数值/视频 A/B | 同一 checkpoint、seed 0、4 env 的六项指标全精度一致，见下表 |
| 非根刚体初始化写入 | 已修复；嵌套 drone base link 初始化跳过通用 `RigidPrimView.post_reset()`，两条 transform/velocity 警告消失 |

同一 checkpoint 的确定性 A/B 结果：

| 指标 | `record_video=false` | `record_video=true` |
|---|---:|---:|
| `eval/stats.return` | `-4.532073497772217` | `-4.532073497772217` |
| `eval/stats.net_target_dist` | `1.4590061902999878` | `1.4590061902999878` |
| `eval/stats.net_height` | `4.236392974853516` | `4.236392974853516` |
| `eval/stats.uprightness` | `-0.10752630233764648` | `-0.10752630233764648` |
| `eval/stats.action_smoothness` | `-0.00011424622789490968` | `-0.00011424622789490968` |
| `eval/stats.episode_len` | `91.75` | `91.75` |

### 13.9 多环境 clone 的特殊处理

`GridCloner` 对这一混合引用/嵌套 articulation 拓扑存在两个互补失败模式：

- `replicate_physics=false` 时，克隆环境会缺少部分 net articulation links；
- `replicate_physics=true` 时，克隆环境会缺少 referenced drone base links。

`IsaacEnv` 因此增加可选 `_post_clone()` hook。`NetCaptureCloth` 在第一次 `SimulationContext.reset()` 解析 PhysX 之前：

1. 将 env 1..N 中 GridCloner 生成但不完整的 `Group_0` 设为 inactive；
2. 在对应环境内直接 author 独立 `Group_1` 物理树；
3. 保留 GridCloner 对 target 等纯视觉 prim 和环境 Xform 的复制；
4. 再执行 collision filtering 和首次 PhysX parse。

该方案避免混合 topology replication 的 CUDA assert，并已由 4/32 环境测试覆盖。它的代价是初始化阶段 author 时间和 USD 内存高于真正的 physics replication，但训练期仍由同一批 GPU tensor views 批量访问。

### 13.10 正式训练、周期录像和 checkpoint-only 评估命令

Hydra search path 相对 `scripts/` 解析，因此以下命令必须先进入该目录；直接在仓库根运行 `python scripts/train.py ...` 会找不到 `algo/mappo`。

高吞吐无渲染训练：

```bash
cd /home/yjq/OmniDrones/scripts
DISPLAY="" python train.py \
  task=NetCapture/NetCaptureCloth \
  algo=mappo_netcapture \
  task.env.num_envs=32 \
  headless=true \
  record_video=false \
  eval_interval=100 \
  save_interval=100 \
  wandb.mode=online
```

训练过程中定期生成原生 Isaac RTX 视频：

```bash
cd /home/yjq/OmniDrones/scripts
DISPLAY="" python train.py \
  task=NetCapture/NetCaptureCloth \
  algo=mappo_netcapture \
  task.env.num_envs=4 \
  headless=true \
  record_video=true \
  viewer.resolution="[640,368]" \
  eval_interval=100 \
  save_interval=100 \
  wandb.mode=online
```

`record_video=true` 必须在进程启动时给出，使 `init_simulation_app()` 一开始选择 rendering Gym experience；不能先用 lightweight headless experience 启动，再在运行中加载完整 RTX stack。无视频进程不会加载 Replicator，并只设置 Torch seed。

新增的 `eval_only=true` 可以直接加载任意结构兼容 checkpoint，不收集训练 batch、不更新 policy、也不另存覆盖 checkpoint：

```bash
cd /home/yjq/OmniDrones/scripts
DISPLAY="" python train.py \
  task=NetCapture/NetCaptureCloth \
  algo=mappo_netcapture \
  task.env.num_envs=4 \
  eval_only=true \
  resume=/absolute/path/to/checkpoint_XXXX.pt \
  record_video=true \
  viewer.resolution="[640,368]" \
  wandb.mode=offline
```

在线模式会把 `wandb.Video` 上传到 run；offline 模式的 MP4 位于：

```text
scripts/wandb/offline-run-*/files/media/videos/
```

### 13.11 Isaac Sim 4.1 首帧 articulation 根同步限制

严格日志验收仍有一个不能冒充“已消除”的 Isaac 4.1 限制。第一次从关闭渲染切换到 RTX 动态帧时，renderer 对每个 articulation root 调用一次：

```text
PxArticulationLink::setGlobalPose(): it is illegal to call this method if
PxSceneFlag::eENABLE_DIRECT_GPU_API is enabled!
```

实测规律严格为每 articulation 一次：1 env 为 5 条，4 env 为 20 条；同一训练进程的后续三次周期 evaluate 不再重复。延迟 render、预热 RTX、切换 flatcache/Fabric、隐藏 net visual、拆分 physics/render step 均不能消除；对照任务 `TransportHover` 也会对它唯一的 articulation root 产生同类一次性消息。

这与旧 NetCapture 每次 reset 对全部独立刚体重复非法写 pose/velocity 不同：

- 新任务的 tensor 指标与有/无视频 rollout 全精度一致；
- 600 步视频内约束残差保持毫米级；
- warning 不随 episode reset 或周期 evaluate 重复；
- 没有 `PxRigidDynamic` pose/velocity 非法写入、CUDA error、`ERROR_DEVICE_LOST` 或 GPU crash。

测试脚本默认仍将任何 Direct-GPU 消息视为失败；只有显式传入 `--allow-root-sync-warning` 才允许不超过 `envs × 5` 条完全匹配的首帧根同步消息，其他 Direct-GPU/GPU 错误仍然失败：

```bash
DISPLAY="" python scripts/test_net_capture_cloth_scene.py \
  --envs 4 --resets 3 --steps 600 \
  --width 640 --height 368 \
  --allow-root-sync-warning
```

因此，计划中的功能目标和物理一致性指标已经通过；“日志中零 `eENABLE_DIRECT_GPU_API`”这一字面指标在 Isaac Sim 4.1 原生 RTX 首帧上没有满足，应作为已量化的引擎限制跟踪，而不能静默从验收标准中删除。

### 13.12 当前建议

- 新训练优先使用 `task=NetCapture/NetCaptureCloth`，先以 32 环境无渲染运行短程 reward/NaN 回归，再扩大总 frames。
- 每隔合适的 batch 使用 `record_video=true` 的训练 run 或独立 `eval_only=true` 原生 RTX 评估，不需要等全部训练结束。
- 12 GB 单卡上不要同时启动两个 Isaac 进程；新同进程周期 evaluate 已经避免这一显存竞争。
- 旧 `NetCapture` 和两进程 trace + RTX replay 不删除，用作动力学回归、旧 checkpoint 对照以及新后端出现回归时的稳定 fallback。
- particle-cloth 配置保留为失败边界记录；除非升级 Isaac/PhysX 后重新验证 articulation-link attachment，不应在 4.1 中重新启用。

### 13.13 2026-07-20：长训练第 7 批 NaN 与完整 reset 修复

32 环境首次长训练在 `14,336 frames`（第 7 批附近）出现：

```text
train/stats.net_target_dist: nan
policy_loss/value_loss/entropy: nan
RuntimeError: cannot reshape tensor of 0 elements into shape [0, 4, -1]
```

最后的 reshape 不是根因。真实故障链为：

1. tether reset 只移动 articulation root、清 joint velocity，没有恢复 joint position；
2. 短 episode 反复 reset 时，当前绳形被保留，D6 swing 形变跨 episode 累积；
3. 某个 net/rope articulation 最终静默进入非有限状态；
4. 旧终止条件只检查 `drone_states` 的 NaN，没有检查 net positions/velocities、Inf 或约束残差；
5. 非有限 observation/reward 进入 critic、GAE 和 ValueNorm，随后污染 actor/critic 参数；
6. 下一批 rollout 大量一步 reset，MAPPO 某个 minibatch 过滤 `is_init` 后为空，才出现 0-element reshape。

最终修复包括：

- 初始化时保存四棵 tether articulation 的实际 joint positions；
- 每次 reset 同时恢复 tether root pose/velocity、captured joint positions 和 joint velocities；
- 对 drone、net positions、net velocities、effort、attachment residual 和 virtual-edge residual 做逐环境有限性检查；
- 在 attachment `>0.10 m`、virtual edge `>0.15 m` 或速度/位置越过安全域时，以有限终端 observation 和 `-10` penalty 提前结束 episode；
- 只有真正 NaN/Inf 的终端 observation 才替换为有限零值，普通安全终止保留真实状态；
- GPU spring force 路径不再向 PhysX 提交 NaN/Inf force；
- MAPPO 在 GAE 前验证 reward/value/next-value，并安全跳过全 `is_init` 的空 minibatch；如果仍收到非有限数据，会报告明确张量名称和数量，而不是模糊 reshape 错误。

修复后实测：

| 测试 | 结果 |
|---|---|
| 4 env，20 次显式 reset + 120 步/2 次自动 reset | 通过；最大 attachment `3.98 mm`，virtual edge `11.35 mm` |
| 32 env，无渲染 MAPPO 30 批 | 通过 `61,440 frames`，是原失败点的 4.3 倍；无 NaN/Inf |
| 第 30 批 | rollout 约 `1291 FPS`，`net_target_dist=3.2031`、`episode_len=27.20`、`return=0.2119`，loss/gradient 全部有限 |
| 32 env，`record_video=true` 8 批 + final RTX | 通过 `16,384 frames` 并完成 final evaluate；无 CUDA、Vulkan 或 MAPPO 错误 |

安全终止的主要原因是随机初始策略将 soft attachment 拉伸超过 10 cm，少量事件同时超过 15 cm virtual-edge residual；没有检测到实际 nonfinite 事件。该终止属于任务有效域约束，并通过 `-10` penalty 向策略提供避免过度拉伸的学习信号。

## 14. 2026-07-23：自由坠落局部最优、闭环飞控与课程学习修复

### 14.1 长训练并非“还没学会”，而是学会了关电机

对 `offline-run-20260720_165105-mjff6nps` 的 W&B 二进制历史、checkpoint 和
`recording_999/1999` 逐项检查后确认：2.048M 与 4.096M frames 的确定性评估指标
逐位相同，`episode_len=52.09375`、`net_height=-0.5599`、
`net_target_dist=5.6650`，但 `return=+5.1545`。策略熵从约 5.69 降到 0.28，说明
策略已收敛，不是探索不足。

旧奖励在初始距离约 2.5m 时只有 `exp(-3×2.5)=0.000553` 的目标梯度，而保持水平
每步约有 `+0.1`，零推力又免除 effort penalty；普通坠地只终止、没有失败惩罚。
约 52 步水平自由落体恰好得到 `52×0.1≈5.2`，与实测回报吻合。

同时，旧 MAPPO 使用无界 Normal，但执行器把所有 `action<=-1` 硬裁剪为零推力。
中间 checkpoint 的 actor loc 很快降到约 `-2.1～-2.6`，形成物理效果完全相同的
零推力死区。

### 14.2 `flight_v2` 奖励与有界策略

新奖励改为加性结构：距离、距离进度、网面方向、无人机 upright、存活、相对悬停
effort、分离和平滑项。关键变化包括：

- 距离指数尺度 `3.0→0.8`；
- 增加 `previous_distance-current_distance` 稠密进度；
- effort 相对 nominal hover effort 计算，不再特殊偏爱零推力；
- separation 从全奖励乘数改为独立惩罚；
- 坠地、飞出范围和有限安全违规使用明确的 `-30`；
- 捕获目标连续保持 30 步后奖励 `+10`；
- MAPPO 使用 tanh-squashed Normal，采样与 PPO log-prob 都在 `[-1,1]`。

Isaac-free 学习契约测试确认：悬停单步回报 `1.1231`，远处零推力单步回报
`0.3153`，52 步坠落加终止惩罚后的 episode return 为 `-13.9179`。

### 14.3 为什么仍不能让 RL 从 16 个裸旋翼开始

GPU 常量动作扫描显示，`rotor cmd=-0.14` 只能短时近似悬停：60 步后仍有限，但
90 步 attachment error 已达 1.35m，随后绳端脱离并整体坠落。这说明一个油门工作点
不是长期闭环飞控；即使奖励正确，策略也很难在约 20 步安全窗口内同时发明四架姿态
控制器和协同控制器。

因此 `NetCaptureCloth` 保持每机 4 维动作形状，但将语义改为：

```text
[desired vx, desired vy, desired vz, desired yaw rate]
```

环境把速度积分成持久位置设定值，已有 LeePositionController 负责位置、姿态和旋翼
混控。设定值误差加入 actor/critic 状态。零动作保持编队，RL 只学习四机如何协同移动
网面。绳网额外载荷使用 `+0.8m` 的初始 Z 设定值补偿。

180 步 GPU 闭环扫描中，无人机最终保持在 4.15～4.20m，网面保持在
2.38～3.21m；稳态 attachment/virtual-edge error 约 5.4/6.9cm。正常启动瞬态分别
达到 12.4/30.1cm，因此旧 10/15cm 安全阈值会误杀有效悬停。新阈值设为
25/40cm，仍远低于真实脱离时迅速增长到一米以上的 residual。

### 14.4 四阶段课程与验收

目标改为相对 episode 初始网中心采样，默认阶段为：

1. `hover`：0～2M frames，XY±0.15m、Z 0～0.15m；
2. `lift`：2M～8M，XY±0.25m、Z 0.4～1.0m；
3. `approach`：8M～20M，XY±0.75m、Z 0.75～1.75m；
4. `capture`：20M 后，XY±1m、Z 1.5～2.5m，并启用保持捕获成功。

可用 `task.curriculum.manual_stage=0..3` 锁定阶段，按评估指标手动晋级；详细命令、
晋级标准和中止条件见 `quality_reports/netcapture_training_curriculum.md`。

最终 GPU 回归结果：

| 测试 | 结果 |
|---|---|
| 1 env，10 个 MAPPO batch | episode length `599/600`；无 safety failure、NaN 或饱和 |
| 32 env，2 batch | `1245～1266 FPS`；无 OOM/NaN，连接误差约 6.2/7.5cm |
| 4 env，原生 RTX eval | 301 帧、960×540、9.632s；系统保持飞行形态 |

RTX 首次动态渲染仍出现每个 articulation root 一次的 Direct-GPU 同步消息，即 4 环境
20 条；没有逐帧重复、`PxRigidDynamic` 回退、CUDA/Vulkan crash。该限制与 13.11
记录一致。
