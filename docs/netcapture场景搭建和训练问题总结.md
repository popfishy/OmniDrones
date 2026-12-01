# netcapture场景搭建和训练问题总结

> 本文只记录当前任务 NetCapture/NetCaptureCloth 在场景搭建和强化学习训练中已确认、且对后续实验仍有参考价值的问题。

## 1. 当前实现

当前环境为 Isaac Sim 4.1、PhysX 5、Direct GPU pipeline，任务配置为：

~~~yaml
backend: articulation_tree
controller: LeePositionController
control_mode: lee_velocity
~~~

任务目标是训练四架无人机通过四根绳索携带 \(6\times6\) 网格，接近静止目标并完成稳定捕获。MAPPO 输出有界速度/偏航残差，Lee 控制器负责姿态、推力和基础位置跟踪。

### 1.1 articulation-tree 结构

particle cloth 方案在 Isaac Sim 4.1 中出现了“布料角点 attachment 到 articulation link 后粒子坐标发散”的问题，延后创建 attachment 和显式 attachment points 也未解决。因此当前采用 articulation-tree：

~~~text
36 个网节点，35 条实体生成树边
25 条闭环边：GPU spring-damper
4 棵 tether articulation，每棵包含 12 个绳段和 1 架无人机
4 个绳端与网角：双向 GPU spring-damper
~~~

该结构便于 reset 和 GPU 张量读取，但它是柔性近似模型，不是真实 particle cloth 或硬约束绳网。

### 1.2 挂点和连接力

早期 D6 连接将局部挂点设为零，实际约束了刚体中心，导致绳段穿入无人机并产生异常力矩。当前几何挂点为：

~~~text
drone base_link:  (0, 0, -0.06)
rope seg_0 tip:   (-0.045, 0, 0)
rope seg_11 tip:  (+0.045, 0, 0)
net corner:       (0, 0, 0)
~~~

绳端和虚拟边采用弹簧—阻尼模型：

\[
F=k(q_1-q_2)+d(v_1-v_2),
\qquad \|F\|\le F_{\max}.
\]

当前典型参数为 attachment \(k=20,d=0.5,F_{\max}=2.0\)，virtual edge \(k=4,d=0.2,F_{\max}=0.5\)。因此 attachment_error 是软耦合残差，不是严格为零的关节误差。

### 1.3 平衡模板和碰撞边界

环境创建后先在零策略残差下运行约 120 个 physics steps，使网和绳索自然下垂，再缓存 root、joint 和速度状态；reset 恢复该平衡模板。修改质量、阻尼、连接刚度或控制器后必须重新检查平衡模板。

当前：

~~~yaml
tree.node_collision: false
tree.ground_collision: false
~~~

这避免多 articulation 同时接地时产生非有限状态，但也意味着当前尚未验收网面落地、障碍物碰撞和真实接触包覆。捕获主要由几何条件、相对速度和中央四节点柔性代理判定。

## 2. 训练问题及处理

### 2.1 低层控制退化为悬停或关电机

早期直接学习旋翼/推力，策略需要重新学习低层悬停；旧奖励又给悬停姿态正奖励、对零推力缺少代价，远距离目标奖励梯度很小，容易形成自由坠落局部最优。

当前控制分工为：

- Lee 控制器负责低层飞行；
- guidance 负责团队公共速度、制动和捕获阶段保持；
- MAPPO 只学习协同误差和柔性振荡残差。

动作定义：

\[
a_i\in[-1,1]^4,\quad
v_i^{res}=[0.5a_{ix},0.5a_{iy},0.3a_{iz}],
\quad
\dot\psi_i^{res}=0.2a_\psi.
\]

零残差表示“不修正 guidance”，不表示关闭电机。当前奖励采用距离进度加负代价结构：速度、编队、倾斜、连接、残差、动作变化和时间均为代价；有效入网约 \(+10\)，稳定承载约 \(+30\)，失败和安全终止约 \(-30\)。

### 2.2 非有限状态污染 MAPPO

已确认的故障链为：

~~~text
reset/柔性连接发散
→ 位置、速度、法向量或 reward 出现 NaN/Inf
→ value、GAE 或 normalizer 被污染
→ MAPPO 报 non-finite rollout tensors
~~~

至少检查 drone、rope、net 的位置/速度、spring force、法向量、目标几何量、observation、reward、value 和 advantage。方向向量使用：

\[
safe\_normalize(x)=\frac{x}{\max(\|x\|,\epsilon)},
\qquad \epsilon\approx10^{-6}.
\]

安全终止时先将终端 observation/reward 处理为有限值，避免单个环境污染整个 rollout。

### 2.3 attachment_error 安全终止

四个网角和绳端的连接误差为：

\[
e_i=\|q_i^{corner}-q_i^{rope}\|_2,
\qquad
e_{att}^{max}=\max_i e_i.
\]

当 \(e_{att}^{max}>0.25\,m\) 时安全终止。日志中的 attachment_error 常为平滑统计值，不能替代瞬时最大值，因此均值较小而 safety_failure 较高并不矛盾。一次续训评估中曾观察到 success=0.281、safety_failure=0.719，而平滑 attachment_error 仅约 0.113；这类结果应优先检查瞬时最大连接误差，而不是直接继续增加训练帧数。

排查时记录每根绳的瞬时误差、virtual edge 最大误差、reset 后步数、触发环境和最大速度。推荐顺序：

1. 判断 reset 后是否立即超限；
2. 若是，修复平衡模板、root/joint/velocity 恢复，并增加短 settle window；
3. 若在控制中逐渐增大，检查 residual action、编队反馈和连接阻尼；
4. 物理稳定后再扫描 damping 和 solver iterations；
5. 不以永久放宽安全阈值替代根因修复。

## 3. 课程和 checkpoint 原则

课程分为：

| 阶段 | 任务 |
|---|---|
| approach | 携网接近预捕获点、制动和保持，不释放 |
| near_capture | 释放、上兜和近距离稳定捕获 |
| full_capture | 远距离捕获并混入近距离/已捕获状态防止遗忘 |

阶段晋级应由多次确定性评估通过，不能依据单个视频或单个 episode。晋级时保留 actor，但恢复探索标准差并重置 value normalizer。

动作、观测、奖励或物理接口改变后，不应直接续训旧 checkpoint；必要时只继承 actor，并重新初始化 critic、optimizer 和 value normalizer。

## 4. 验证方法

纯 Torch 契约：

~~~bash
python scripts/test/test_netcapture_capture_contract.py
python scripts/test/test_netcapture_learning_contract.py
~~~

单环境 reset/物理稳定性：

~~~bash
DISPLAY="" python scripts/test/test_net_capture_cloth_scene.py \
  --envs 1 --resets 100 --steps 600 --no-video
~~~

多环境与 RTX 评估：

~~~bash
DISPLAY="" python scripts/test/test_net_capture_cloth_scene.py \
  --envs 4 --resets 3 --steps 600 \
  --width 640 --height 368 --allow-root-sync-warning
~~~

训练阶段至少观察：

~~~text
success / failure / safety_failure
episode_len
staging distance
cruise_speed / cruise_alignment / near_speed
attachment_error_max / virtual_edge_error_max
action saturation
capture ready / hold counter
~~~

若 safety_failure 高，先查 reset、连接和数值稳定性；若安全稳定但接近失败，再查 guidance、奖励和课程；若接近成功但捕获失败，再查释放/承载计数和目标相对速度。

## 5. 已完成的关键验证

以下结果用于判断当前实现是否回归正常，不代表已经证明任务训练成功：

| 验证项目 | 结果 |
|---|---|
| 单环境 100 次 reset、连续物理步 | 无 NaN/Inf，连接状态保持有限 |
| 多环境 GPU rollout 压力测试 | 无 OOM，未复现早期 rollout 非有限故障 |
| 同进程 RTX evaluate | 物理状态和视频形态一致 |
| 纯 Torch 奖励契约 | 悬停回报高于自由坠落，失败回报为负 |

## 6. 当前限制

1. 当前是 articulation-tree 柔性近似，不是真实 particle cloth。
2. 闭环边和绳网角点连接使用有限力 spring-damper，不是硬约束。
3. 网节点和地面碰撞关闭，真实接触捕获尚未完成验收。
4. 捕获代理针对中央四节点和静止目标，不代表通用目标捕获。
5. 当前实验尚未加入域随机化和复杂障碍物。

## 7. 旧版场景搭建中的重要问题

以下问题发生在当前 articulation-tree 方案形成之前，保留它们是为了说明场景结构演化的原因。

### 7.1 particle cloth 与 articulation link 的 attachment 不稳定

旧方案将 PhysX particle cloth 的角点直接 attachment 到绳索 articulation link。Isaac Sim 4.1 在首次 PhysX parse 后会出现 stale attachment，粒子位置迅速发散并产生 NaN；修改 attachment 创建时机和局部坐标后仍无法稳定解决。

**结论：** 当前任务放弃 particle cloth，改用 articulation-tree 加 GPU spring-damper 的柔性近似。

### 7.2 大量独立刚体导致 reset 状态管理复杂

旧版每个环境包含无人机、旋翼、绳段、网节点和网边等大量独立刚体。reset 时逐个写入 pose、linear velocity 和 angular velocity，在 Direct GPU/Fabric 与 RTX 同步同时启用时容易出现状态所有权冲突，表现为 PhysX GPU API 警告、状态不同步或数值异常。

**结论：** 当前通过 articulation-tree 合并网和绳索状态，reset 主要恢复 articulation root、joint position 和 joint velocity。

### 7.3 D6 约束局部挂点错误

旧版 drone、rope 和 net 的 D6 局部挂点均设为零，约束对象实际位于刚体中心，而非视觉模型的真实连接端点。这会导致绳段穿入无人机、连接产生异常力矩，并放大训练初期的网面振荡。

**结论：** 当前显式设置 drone base、绳段端点和网角的物理挂点，并仅保留必要的摆动自由度。

### 7.4 嵌套 articulation 的复制拓扑不完整

旧版直接依赖通用 GridCloner 复制带有嵌套 articulation 和跨部件连接的场景，部分环境可能缺少完整物理树或连接关系，导致单环境正常而多环境异常。

**结论：** 当前在首次 PhysX parse 前为各环境独立 author 完整 articulation-tree，再进行多环境训练。

### 7.5 多 articulation 同时接地导致非有限状态

旧版开启网节点和地面碰撞时，多个柔性部件可能同时接触地面，接触冲量与关节约束叠加后会产生异常速度或非有限状态。

**结论：** 当前关闭网节点和地面碰撞，使用安全高度终止；真实接触捕获需要单独的物理方案和回归测试，不能直接恢复旧配置。
