# NetCapture 域随机化与自动课程策略归档方案

## Summary

- 域随机化作为一次全新实验，从 stage 0、随机初始化策略开始训练，不加载当前无域随机化 checkpoint。
- 保持现有固定课程时间表：`hover 0–2M`、`lift 2–8M`、`approach 8–20M`、`capture 20–100M`。
- 一条训练命令自动完成全部阶段，并在阶段边界自动导出刚完成阶段的策略。
- 每阶段策略同时保存到不可变 run 归档目录和固定 `latest` 目录；现有 W&B checkpoint、离线视频和 1920×1080 分辨率保持不变。
- 实施前将本方案原样保存为 `docs/plans/2026-07-24-netcapture-domain-randomization-and-auto-curriculum.md`。当前规划阶段不修改文件。

## Domain Randomization

### 配置接口

在 `NetCaptureCloth` 任务配置中新增：

```yaml
domain_randomization:
  enabled: false
  stage_strength: [0.25, 0.50, 0.75, 1.00]

  drone:
    mass_scale: [0.90, 1.10]
    inertia_scale: [0.85, 1.15]
    com: [-0.01, 0.01]
    t2w_scale: [0.90, 1.10]
    f2m_scale: [0.90, 1.10]
    drag_coef_scale: [0.80, 1.20]
    tau_up: [0.36, 0.50]
    tau_down: [0.36, 0.50]

  structure:
    net_mass_scale: [0.90, 1.10]
    rope_mass_scale: [0.90, 1.10]
    virtual_edge_stiffness_scale: [0.90, 1.10]
    virtual_edge_damping_scale: [0.90, 1.10]
    attachment_stiffness_scale: [0.90, 1.10]
    attachment_damping_scale: [0.90, 1.10]
    force_limit_scale: [0.95, 1.05]

  reset:
    common_velocity_xy: [-0.10, 0.10]
    common_velocity_z: [-0.05, 0.05]

  wind:
    max_acceleration: 0.50
    min_period: 1.0
    max_period: 5.0
    modes: 3
```

- `stage_strength` 按课程阶段缩放所有区间宽度。例如 stage 0 的质量范围实际为 `0.975–1.025`，stage 3 才使用完整 `0.90–1.10`。
- 无人机参数按 episode、按无人机独立采样；四架无人机不强制完全相同，以覆盖电机、质量和质心不一致。
- 网节点使用每环境统一质量缩放，保留角点与普通节点的质量比例；所有绳段使用每环境统一缩放，避免不真实的逐段随机质量跳变。
- 虚拟边和挂点参数改为按环境张量，保持同一张网内部材料一致。
- 初始速度作为五个 articulation root 的共同速度写入，不引入初始绳端相对冲击。
- 阵风采用每环境统一的水平多正弦风场，四架无人机处于同一风场；力按各机实际质量换算，stage 0 最大约 `0.125 m/s²`，stage 3 最大 `0.50 m/s²`。
- Lee 控制器继续使用标称参数，不把随机质量和推力参数同步给控制器；这种模型失配正是策略需要适应的内容。
- 训练和评估都启用相同阶段强度。评估使用固定 seed，因此同一阶段的 Full HD 视频具有可比性。
- 修正 NetCapture reset 调用，使训练使用 `train` 分布、评估使用 `eval` 分布；随机化参数不加入 actor 或 critic 观测，只作为日志诊断项。

### 暂不加入

第一版不随机化以下内容：

- 网格尺寸、绳长、挂点几何和无人机数量；
- PhysX solver iteration、碰撞开关和 topology；
- 地面摩擦与恢复系数，因为当前有效 episode 不依赖落地碰撞；
- observation noise、动作通信延迟和丢包；
- particle cloth 参数；
- 独立节点/绳段的高频随机质量；
- 超出现有 safety threshold 的冲击力。

这些变化会改变观测契约、几何约束或已验证的 Direct-GPU 稳定边界，应在第一版域随机化通过长训练后单独扩展。

### 监控指标

新增并写入 W&B：

```text
stats.randomization_strength
stats.drone_mass_scale
stats.drone_t2w_scale
stats.drone_tau_mean
stats.net_mass_scale
stats.rope_mass_scale
stats.virtual_edge_scale
stats.attachment_scale
stats.wind_acceleration
```

现有 `attachment_error`、`virtual_edge_error`、`failure`、`safety_failure` 和动作饱和率继续作为主要安全指标。

## Automatic Curriculum and Checkpoint Export

### 阶段导出行为

训练循环在每个 batch 开始时记录 rollout 所属阶段，完成该 batch 的 MAPPO 更新后再推进绝对课程帧数。若阶段发生变化：

1. 使用刚完成阶段的数据完成最后一次 policy update；
2. 导出上一阶段 checkpoint；
3. 更新课程到下一阶段；
4. 后续评估视频使用新阶段；
5. 训练不中断，不重新创建 optimizer、ValueNorm 或 W&B run。

由于 batch 为 2,048 frames，导出帧数记录实际跨越边界的绝对帧数，而不是伪装成精确的 2M/8M/20M。

正常完成 100M 后，将最终策略导出为 stage 3 策略。手动中断时不把未完成阶段标记为完成，仍保留现有周期 checkpoint。

### 固定目录结构

```text
checkpoints/netcapture_curriculum/
├── runs/
│   └── <wandb-run-id>/
│       ├── stage_0_hover_frames_<N>.pt
│       ├── stage_1_lift_frames_<N>.pt
│       ├── stage_2_approach_frames_<N>.pt
│       ├── stage_3_capture_final_frames_<N>.pt
│       └── manifest.json
└── latest/
    ├── stage_0_hover.pt
    ├── stage_1_lift.pt
    ├── stage_2_approach.pt
    ├── stage_3_capture.pt
    ├── final.pt
    └── manifest.json
```

- `runs/<run-id>` 永不覆盖其他 run。
- `latest` 使用完整文件副本而不是软链接，保证目录移动或复制后仍可加载。
- 写入采用临时文件加原子替换，避免训练中断留下半个 checkpoint。
- 每个 checkpoint 保留现有 actor、critic、optimizer、ValueNorm 和 `_training_frames`，并增加：
  - `_curriculum_stage`
  - `_curriculum_stage_name`
  - `_domain_randomization_enabled`
  - `_source_run_id`
- manifest 记录任务、算法、seed、实际帧数、课程边界、域随机化强度、归档路径、latest 路径和 resume 来源。
- 断点续训根据 `_training_frames` 恢复当前阶段，只导出恢复后真正完成的阶段；此前阶段继续由原 run 归档和 `latest` 保存。

### 新配置

```yaml
curriculum:
  manual_stage: -1
  export:
    enabled: true
    root_dir: ../checkpoints/netcapture_curriculum
    update_latest: true
```

非 NetCapture 任务及 `export.enabled=false` 时保持现有 `train.py` 行为。

### 最终训练命令

```bash
cd /home/yjq/OmniDrones/scripts

python train.py \
  algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  task.domain_randomization.enabled=true \
  task.curriculum.manual_stage=-1 \
  task.curriculum.export.enabled=true \
  task.env.num_envs=32 \
  total_frames=100_000_000 \
  eval_interval=500 \
  save_interval=500 \
  headless=true \
  record_video=true \
  viewer.resolution="[1920,1080]" \
  wandb.mode=offline \
  wandb.run_name=NetCaptureCloth-domain-randomized-curriculum
```

## Test Plan

- 纯张量测试：
  - 验证四个 stage strength 的插值范围；
  - 验证采样值全部位于配置范围；
  - 验证同 seed 的评估随机化完全一致；
  - 验证每环境共享的网/绳比例与按无人机独立采样行为。
- GPU 物理回归：
  - DR 关闭时，现有 NetCaptureCloth 结果和学习契约不变；
  - 1 env、4 env 分别运行多次 reset 和至少 600 steps；
  - 检查质量写入、风力、root 初速度和耦合参数不会产生 NaN、CUDA/PhysX 禁止调用或 safety error 激增。
- 训练 smoke：
  - 4 env 运行至少两个 PPO update；
  - 检查随机化统计、梯度、reward、checkpoint load 全部有限；
  - 评估阶段确认 train/eval 分布切换正确。
- 自动课程测试：
  - 使用缩短的测试边界触发全部四个阶段；
  - 验证每个阶段只导出一次；
  - 验证归档文件、`latest` 文件和 manifest 内容一致；
  - 从 stage 1/2 checkpoint resume，确认不重复覆盖已完成阶段且能继续导出后续阶段。
- 最终验收：
  - 32 env 短训练无非有限状态；
  - Full HD 视频正常生成；
  - `latest/stage_*.pt` 均可单独加载评估；
  - 自动课程正常完成时无需手工填写任何中间策略路径。

## Assumptions

- 当前无域随机化训练只用于验证环境与奖励，不作为新实验的初始化策略。
- 自动晋级严格采用现有固定帧数，不增加基于指标的暂停或晋级门槛。
- 用户通过周期 Full HD 视频和 W&B 指标监控异常，必要时手动终止。
- 第一版优先保证 Direct-GPU 稳定与可复现性，采用逐阶段渐强的保守随机化范围。
- 实现时保留当前工作区中将 `quality_reports` 移动到 `docs` 的用户改动，不覆盖或回退这些文件。
