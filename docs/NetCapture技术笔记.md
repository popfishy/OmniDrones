# NetCapture 技术笔记

## 运行环境与入口

本项目在 OmniDrones 上开发四机柔性绳网仿真。近期的过门、定时装载和时标跟踪实验在 Linux、Conda `sim`、Isaac Sim 4.1.0（`4.1.14801.71533b68.gl`）与 RTX 4070 Ti 上完成。实测依赖为 Python 3.10.20、PyTorch 2.2.2 + CUDA 11.8、TorchRL 0.5.0、TensorDict 0.5.0。门道任务使用 PhysX Direct GPU，配置步长为 0.016 s，时标评估从仿真读取的实际步长为 1/62 s。各场景的训练、冻结测试和录像命令见实验总结，解析后配置随每次评估归档。 [项目安装文档](source/installation.rst) · [按任务复现](四机绳网实验总结与论文路线.md#训练测试与回放复现)

| 用途 | 主要入口 |
| --- | --- |
| 早期静止目标原型 | [`NetCaptureCloth` 配置](../cfg/task/NetCapture/NetCaptureCloth.yaml) · [环境实现](../omni_drones/envs/net_capture/net_capture_cloth.py) |
| 四机网和吊索复用模型 | [`tree_utils.py`](../omni_drones/envs/net_capture/tree_utils.py) |
| 门道、载荷、队形和时标轨迹 | [环境目录](../omni_drones/envs/transport/) · [训练](../scripts/train.py) · [冻结策略评估](../scripts/eval_net_gate.py) |
| 三维机动课程 | [轨迹生成器](../omni_drones/envs/transport/spatial_trajectory.py) · [分级配置](../cfg/task/NetGateTrajectoryManeuverLevels.yaml) · [套件入口](../scripts/run_net_gate_maneuvers.py) |
| 载荷物理验证 | [固定试件](../scripts/test/check_ball_support_physics.py) · [独立悬绳台架](../scripts/test/check_breakaway_rope.py) |
| 室内悬球承接 | [任务配置](../cfg/task/NetSuspendedBall.yaml) · [评估与录像](../scripts/eval_net_suspended_ball.py) |
| 柱林穿越与双机型回放 | [分行柱林评估](../scripts/eval_net_forest.py) · [二维柱林评估](../scripts/eval_net_forest_random.py) · [自研机配置](../cfg/task/NetForestRandomDifferential.yaml) |

## 模型和训练接口

- 基线采用 4 架 Hummingbird、4 根各 12 节的吊索和 6 × 6 节点网。网用 35 条关节树边连接，另外 25 条闭环边及 4 个绳端与网角连接用带限幅的双向弹簧阻尼力。`attachment_error` 是绳端与网角的几何偏差。`DifferentialUAV` 在相同的柔性网结构上完成了三张二维柱林代表地图的保守时标复测。 [柔性网实现](../omni_drones/envs/net_capture/tree_utils.py) · [门道基线配置](../cfg/task/NetGate.yaml) · [双机型结果](../quality_reports/26-12-08-net_forest_random_rotors/README.md)
- Lee 控制器执行基础跟踪。`NetCaptureCloth` 原型的 MAPPO 残差为三轴速度与偏航速率，门道时标轨迹任务则使用平滑的三轴位置残差。零残差运行中参考和底层控制器持续工作。各任务的动作、观测、奖励和成功判据以本任务的实现及配置为准。 [静止目标配置](../cfg/task/NetCapture/NetCaptureCloth.yaml) · [时标控制](../omni_drones/envs/transport/net_gate_trajectory.py)
- `NetCaptureCloth` 的现行静止目标配置保留 `approach`、`near_capture`、`full_capture` 三阶段，连续通过确定性评估才晋级，域随机化默认关闭。早期 `hover/lift/approach/capture` 四阶段固定帧数表和域随机化参数属于方案记录。后续需要比较随机化时，应先冻结当前可复现基线，再按实验变量增加扰动。 [课程实现](../omni_drones/envs/net_capture/curriculum.py) · [现行配置](../cfg/task/NetCapture/NetCaptureCloth.yaml)

## 保留的故障经验

| 现象 | 核验和处理 |
| --- | --- |
| 早期粒子布料挂到 articulation link 后发散 | 当前主要实验采用关节树和有限力软连接。早期 D6 挂点设在刚体中心会使绳段穿入机体，应检查真实端点的局部坐标。 |
| 单环境正常，多环境缺链或 reset 错位 | `NetGate` 为复制环境独立搭建完整关节树，重置到场景定义的未加载构型，并刷新 GPU 链节位姿后让网自然下垂。`NetCaptureCloth` 原型另有平衡模板，比较两者时记录实际初始化流程。 |
| NaN/Inf 污染 rollout | 先检查重置后和首个物理步的 root、joint、绳端和网状态，随后检查观测、reward、value 和 advantage。首步无效和飞行中的物理失稳分别记录。场景复测覆盖单环境、并行环境和部分重置。 |
| 平滑 `attachment_error` 不高但安全终止频繁 | 同时读取每根绳的瞬时误差和首个超限步。历史诊断中成功率约 28.1%，安全终止率约 71.9%，日志中平滑误差约 0.113 m，原型使用的瞬时终止线为 0.25 m。高难轨迹的巡航验收线是独立设定的 0.12 m。 |
| 训练后的通过率与零残差接近 | 先冻结参考、物理场景和种子，再比较零残差、冻结策略与新策略。检查学习残差具体改变了位置误差、恢复时刻或通过净空中的哪一项。 |

故障诊断应优先定位首次失效。若重置后立即超限，查状态恢复和仿真同步。若飞行中逐步放大，查连接误差、队形振荡、残差与控制饱和。在模型或接口变更后，用契约测试和物理短跑核验检查点是否兼容，再决定是否续训。 [门道重置测试](../scripts/test/check_net_gate_trajectory_reset.py) · [原型场景测试](../scripts/test/test_net_capture_cloth_scene.py) · [原型训练契约](../scripts/test/test_netcapture_learning_contract.py)
