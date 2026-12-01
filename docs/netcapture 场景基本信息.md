# OmniDrones / NetCapture 基础上下文

> 本文件用于后续 AI 对话的基础上下文。内容只保留稳定的代码环境、场景结构、控制接口和训练配置；训练报错、异常堆栈、失败日志和具体训练指标不记录在这里。

## 1. 项目与仓库

- 项目：OmniDrones，多旋翼无人机强化学习仿真平台。
- 工作目录：`/home/yjq/OmniDrones`
- 当前分支：`net_capture`
- 当前 HEAD：`d5e1fce`
- 工作区存在未提交的文档和 checkpoint 相关改动，不要执行 `git reset`、`git checkout` 或覆盖现有用户改动。
- Windows 不支持，当前按 Linux + Bash 环境使用。

## 2. 基础软件环境

- Python：3.10
- Isaac Sim：4.1.0
- PhysX：Isaac Sim 4.1 内置 PhysX
- PyTorch：2.2.2 + CUDA 11.8
- 仿真设备配置：`cuda:0`
- TorchRL：
  - `setup.py` / 文档声明版本为 `0.3.1`；
  - 当前运行环境实际检测到版本为 `0.5.0`；
  - 后续排查代码兼容性时，需要区分“仓库声明版本”和“当前实际运行版本”。
- 主要依赖：Hydra、OmegaConf、W&B、TorchRL、TensorDict、Einops、Pandas、MoviePy、AV、H5py 等。
- OmniDrones 通过 `pip install -e .` 安装。
- 主要仿真配置：
  - physics dt = `0.016 s`
  - substeps = `1`
  - `use_gpu_pipeline = true`
  - `use_gpu = true`
  - `device = cuda:0`
  - `use_flatcache = false`
  - `replicate_physics = false`

## 3. 代码结构

- 环境基类：`omni_drones/envs/isaac_env.py`
- NetCapture 主逻辑：`omni_drones/envs/net_capture/net_capture.py`
- 当前 NetCaptureCloth 环境：`omni_drones/envs/net_capture/net_capture_cloth.py`
- articulation-tree 场景结构：`omni_drones/envs/net_capture/tree_utils.py`
- NetCapture 公共配置与实体组：`omni_drones/envs/net_capture/utils.py`
- 捕获几何、状态机和代理力：`omni_drones/envs/net_capture/capture.py`
- 飞行奖励：`omni_drones/envs/net_capture/flight_reward.py`
- 自动课程：`omni_drones/envs/net_capture/curriculum.py`
- MAPPO：`omni_drones/learning/ppo/mappo.py`
- 训练入口：`scripts/train.py`
- Hydra 训练配置：`scripts/train.yaml`
- 任务配置：
  - `cfg/task/NetCapture/NetCapture.yaml`
  - `cfg/task/NetCapture/NetCaptureCloth.yaml`
- NetCapture 专用 MAPPO 配置：`cfg/algo/mappo_netcapture.yaml`

## 4. 当前实际使用的场景

当前重点是 `NetCapture/NetCaptureCloth`：

- backend：`articulation_tree`
- 算法：MAPPO
- 无人机：4 架 Hummingbird
- 控制器：LeePositionController
- 控制模式：`lee_velocity`
- 环境数量：32
- 单回合最大长度：1200 physics steps
- 环境间距：24 m
- 网格尺寸：6 × 6
- 网节点数：36
- 网节点间距：0.25 m
- 每架无人机连接 12 个绳段
- 绳段长度参数：0.1 m
- 绳段半径：0.02 m
- 绳段质量：0.01 kg
- 无人机挂点局部坐标：`[0, 0, -0.06]`
- 网节点质量：0.01 kg
- 网角点质量：0.02 kg
- 求解器迭代：position = 16，velocity = 4

`NetCapture/NetCapture` 是旧的刚体节点版本；当前主要研究和训练对象是 `NetCaptureCloth`。

## 5. 柔性网物理模型

当前不是 Isaac Sim 原生 particle cloth，而是为了保持 Direct GPU 稳定性采用的柔性近似：

- 一个 36 节点网 articulation；
- 35 条实体生成树边：30 条水平边和第一列的 5 条垂直边；
- 另外 25 条闭环垂直边使用 GPU spring-damper 力；
- 4 个独立 tether articulation；
- 每个 tether 包含 1 架无人机和 12 个绳段；
- 绳端与网角之间使用双向 GPU 弹簧阻尼耦合；
- 不使用跨 articulation 的 PhysX 硬约束；
- attachment：stiffness = 20.0，damping = 0.5，max force = 2.0；
- virtual edge：stiffness = 4.0，damping = 0.2，max force = 0.5。

因此：

- `attachment_error` 是软耦合残差，不是严格为零的关节误差；
- 当前模型是柔性近似，不等同于真实布料或硬约束绳网；
- `cloth:` 配置块仍保留，主要用于记录原型参数，但当前 backend 不会实际使用 particle cloth。

## 6. 碰撞与目标物体

- 网节点碰撞：关闭；
- 地面碰撞：关闭；
- 无人机自身碰撞保持启用；
- 当前有效 episode 设计为在接触地面前结束，不用于验证真实落地包覆。
- 目标是 0.3 m 立方体；
- 目标质量：0.05 kg；
- 目标初始为静止 GPU 刚体；
- 原生重力初始关闭；目标释放后由任务显式施加重力；
- 捕获后使用中央四个网节点的对称软捕获代理力承载目标。

捕获代理参数：

- `standoff = 0.40 m`
- `rest_offset = 0.15 m`
- `planar capture radius = 0.35 m`
- `drop radius = 0.55 m`
- `impact speed limit = 0.75 m/s`
- `hold relative speed = 0.20 m/s`
- `release_hold = 32 steps`
- `captured_hold = 125 steps`
- `proxy stiffness = 8.0`
- `proxy damping = 1.0`
- `proxy max force = 1.5`

## 7. 控制与动作接口

MAPPO 每架无人机输出 4 维动作，范围为 `[-1, 1]`：

```text
action = [residual_vx, residual_vy, residual_vz, residual_yaw_rate]
```

动作不是直接控制旋翼，而是对 guidance 生成的公共团队运动增加残差：

- residual velocity scale = `[0.5, 0.5, 0.3]`
- residual yaw-rate scale = `0.2`
- max command velocity = `[2.5, 2.5, 1.0]`
- max command acceleration = `[1.5, 1.5, 1.0]`
- max command yaw rate = `0.5`

控制分工：

- Lee 控制器负责低层姿态、推力和基本位置跟踪；
- guidance 负责阶段感知的团队速度、制动、靠近和释放运动；
- MAPPO 学习各无人机的协同残差、编队修正和柔性振荡修正；
- 零动作表示“不增加残差”，不是关闭电机。

## 8. 观测接口

当前启用：

- `ravel_obs: true`
- `ravel_obs_central: true`
- `observe_connection_errors: true`

每架无人机的局部观测包含：

- `obs_self`
- `obs_others`
- `obs_net`
- `obs_target`
- `obs_guidance`
- `obs_connection`
- `obs_command`

中央 critic 使用：

- `state_drones`
- `state_net`
- `state_target`
- `state_guidance`
- `state_connection`
- `state_command`

按当前 Hummingbird、4 架无人机、`capture_v2`、Lee velocity 和连接观测配置推导：

- 每架 actor 的展平观测约为 112 维；
- centralized critic 的展平状态约为 220 维；
- 如果修改无人机型号、观测开关或控制模式，需要重新计算维度。

## 9. 奖励与捕获状态机

当前奖励模式：`reward_mode: capture_v2`

捕获阶段包括：

```text
SUPPORTED → RELEASED → CAPTURED
                         ↘ MISSED / DROPPED
```

主要奖励结构：

- 距离进度奖励；
- 速度跟踪代价；
- 编队误差代价；
- 网面倾斜代价；
- 连接误差代价；
- 残差动作代价；
- 动作平滑代价；
- 时间代价；
- 捕获事件奖励：+10；
- 稳定捕获奖励：+30；
- 失败奖励：-30。

成功条件主要包括目标距离、目标相对速度、网面朝向和持续保持时间。

## 10. MAPPO 配置

启动时通常使用：`algo=mappo_netcapture`。

`cfg/algo/mappo_netcapture.yaml` 是 NetCapture 专用 Hydra preset，组合基础 MAPPO 配置；组合后 `cfg.algo.name` 实际为 `mappo`，算法注册表使用 `omni_drones/learning/ppo/mappo.py` 中的 MAPPO 实现。

当前关键参数：

- shared actor = true
- centralized critic = true
- action distribution = `tanh_normal`
- initial action std = 0.25
- minimum action std = 0.08
- curriculum stage change 时将探索标准差恢复到 0.25
- entropy coefficient = 0.01
- gamma = 0.995
- GAE lambda = 0.95
- train_every = 64
- num_minibatches = 16
- PPO epochs = 4
- actor/critic learning rate 默认约为 5e-4

## 11. 自动课程

当前配置：

- curriculum enabled = true
- `manual_stage = -1`
- promotion mode = `performance`
- evaluation scenarios = 32
- required consecutive evaluations = 3
- domain randomization = false
- checkpoint export root：`checkpoints/netcapture_curriculum`

三个阶段：

1. `approach`
   - 远距离携网接近和制动；
   - 最少约 6M frames，最多约 20M frames。
2. `near_capture`
   - 近距离释放、上兜和稳定捕获；
   - 最少约 8M frames，最多约 24M frames。
3. `full_capture`
   - 远距离完整捕获，并混入近距离和已捕获样本；
   - 最少约 15M frames，最多约 50M frames。

只有连续 3 次确定性评估满足门槛时才自动晋级。手动指定 `manual_stage=0/1/2` 时会冻结在对应阶段。

## 12. 推荐启动方式

从项目根目录进入 `scripts`：

```bash
cd /home/yjq/OmniDrones/scripts
```

当前场景的典型启动命令：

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
  wandb.mode=offline
```

## 13. 现有验证入口

纯 Torch、无需启动 Isaac Sim 的契约测试：

```bash
python scripts/test/test_netcapture_capture_contract.py
python scripts/test/test_netcapture_learning_contract.py
```

当前这两个契约测试均已通过。它们验证的是捕获几何、奖励、课程和有界动作分布，不代表长时间训练结果。

GPU/Isaac 场景测试入口：

```bash
python scripts/test/test_net_capture_cloth_scene.py \
  --envs 1 --resets 2 --steps 20 --no-video --skip-log-check
```

## 14. 必须保留的设计边界

- 当前 NetCaptureCloth 是 articulation-tree 柔性近似，不是真实 particle cloth。
- 网闭环和绳端连接采用有限力 spring-damper，不是硬约束。
- 网节点碰撞和地面碰撞当前关闭。
- 捕获代理只针对中央四节点和当前立方体目标设计。
- 当前未启用域随机化。
- 当前未加入复杂障碍物、真实接触包覆、通信延迟或观测噪声。
- 后续 AI 对话应优先把上述内容视为稳定架构事实；训练日志、报错和具体失败指标应另行作为诊断上下文提供。

