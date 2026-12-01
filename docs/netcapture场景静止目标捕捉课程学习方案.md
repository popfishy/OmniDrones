# netcapture场景静止目标捕捉课程学习方案

## 1. 控制分工

本任务默认采用残差强化学习，不再设置独立的“悬停强化学习”阶段：

- Lee 控制器负责基础姿态、位置跟踪和悬停。
- 确定性引导器负责团队前往预捕获点、制动、上兜和捕获后保持。
- MAPPO 每架无人机输出有界的速度与偏航残差，学习柔性绳网产生的编队误差和振荡修正。
- `task.guidance.enabled=false` 可用于纯 MAPPO 消融实验，但不是默认训练方式。

空策略残差的含义是“不修正引导器”，而不是要策略自行学会抵消固定载荷。

## 2. 物理初始化与载荷前馈

环境创建后先在无策略残差下运行 `120` 个物理步，让柔性网和绳索自然下垂，再缓存无人机、绳索、网节点和关节状态。后续 reset 始终恢复这个真实平衡模板，目标位置也相对平衡网心采样。

不再使用 `lee_load_compensation_z` 制造恒定位置误差。环境按网节点、绳段和已捕获目标的质量，为每架无人机计算竖直 `target_acc` 前馈。空网质量总是被补偿；只有在 `CAPTURED` 状态才加入目标质量。

## 3. 引导与捕获流程

1. `SUPPORTED`：网心前往目标下方的预捕获点。距离较远时巡航速度约 `2.0 m/s`，在 `3 m` 内制动，进入 `0.5 m` 时速度不高于约 `0.2 m/s`。
2. 预捕获点的居中、高度、速度和网面朝向连续满足 `0.512 s` 后释放目标。
3. `RELEASED`：引导器保持水平居中，并给出约 `0.225 m/s` 的法向上兜速度。
4. 目标以允许的低冲击速度穿过中央捕获面后进入 `CAPTURED`。
5. `CAPTURED`：公共速度参考归零，通过位置保持、编队误差和相对速度反馈抑制振荡，稳定承载至少 `2 s`。

MAPPO 速度残差默认上限约为 `[0.5, 0.5, 0.3] m/s`，偏航只允许小幅修正。观测显式包含预捕获点误差、引导速度、单机编队误差、释放准备进度和稳定承载进度。

## 4. 三阶段课程

| 阶段 | 训练分布 | 任务 | 最少/最多帧 |
|---|---|---|---:|
| 0 `approach` | 水平 `3–10 m`，高差 `1–2.5 m`，目标不释放 | 携网接近、制动并稳定停在预捕获点 | 6M / 20M |
| 1 `near_capture` | 80% 近距离完整捕获，20% 已捕获承载初始化 | 释放、上兜、入网和稳定承载 | 8M / 24M |
| 2 `full_capture` | 70% `5–10 m`完整捕获，20% 近距离，10% 已捕获 | 完整远距离捕获并防止遗忘 | 15M / 50M |

每个阶段连续三次通过 32 个确定性场景的门控评估后才晋级。晋级时保留 actor 和 critic 权重，将策略标准差恢复到 `0.25`，并清空 value normalizer。策略标准差在任何阶段都不会低于 `0.08`。

三阶段最大预算合计为 94M 帧。达到最大阶段预算仍未通过时，保存 `blocked_stage_<N>_<name>.pt` 后停止，不会错误晋级。

## 5. 奖励原则

所有持续性项都以理想状态为零，偏离时产生负代价：

- 只有真实接近预捕获点才获得距离势能差正奖励。
- 引导速度跟踪误差、编队误差、网面倾斜、连接误差、残差动作、动作变化、过度能耗和过近机间距都是惩罚。
- 每步时间代价为 `-0.01`，原地等待不会获得正回报。
- 有效入网 `+10`，稳定承载成功 `+30`。
- 漏捕、掉落、越界和安全失败为 `-30`。
- 释放前、释放后和捕获后的理想持续奖励处于同一标尺，不再存在停在释放条件外更划算的奖励断层。

## 6. 强化学习输入、输出与数学定义

### 6.1 物理状态

并行环境数量为 \(N\)，无人机数量为 \(K=4\)，网格为 \(6\times6\)。网心和网心速度为：

\[
c=\frac{1}{36}\sum_{j=1}^{36}p_j,
\qquad
v_c=\frac{1}{36}\sum_{j=1}^{36}v_j.
\]

使用四个网角计算网面法向量：

\[
a=p_{01}-p_{00},
\qquad
b=p_{10}-p_{00},
\qquad
n=normalize(b\times a).
\]

网角与绳端通过软弹簧阻尼力连接：

\[
F_i^{att}
=k_a(q_i^{corner}-q_i^{rope})
+d_a(u_i^{corner}-u_i^{rope}),
\]

并限制力的最大值。因此 attachment_error 是软耦合几何残差，不是被硬约束为零的误差。

### 6.2 Actor 观测输入

第 \(i\) 架无人机的局部观测记为 \(o_i\)，由以下字段组成并展平：

\[
o_i=
[o_i^{self},o_i^{others},o_i^{net},o_i^{target},
o_i^{guide},o_i^{connection},o_i^{command}].
\]

主要字段定义为：

\[
o_i^{self}=[c-p_i,\;s_i^{drone},\;onehot(i)],
\]

\[
o_i^{others}
=[p_j-p_i,\;\|p_j-p_i\|,\;s_j^{drone}]_{j\ne i},
\]

\[
o_i^{net}=[c-p_i,\;v_c,\;n],
\]

\[
o_i^{target}
=[p^T-p_i,\;v^T,\;onehot(phase)],
\]

\[
o_i^{guide}
=[p^{stage}-c,\;v^{guide},\;e_i^{form},\;q_{release},\;q_{hold}],
\]

\[
o_i^{connection}
=[q_i^{corner}-q_i^{rope},\;
\|q_i^{corner}-q_i^{rope}\|,\;
e_{virtual}^{max}],
\]

\[
o_i^{command}
=[p_i^{cmd}-p_i,\;v_i^{cmd},\;\psi_i^{cmd}].
\]

其中 \(p^{stage}\) 是预捕获点，\(e_i^{form}\) 是单机编队误差，\(q_{release}\) 和 \(q_{hold}\) 分别表示释放准备、稳定承载的计数进度。集中式 critic 接收所有无人机、网、目标、连接和控制指令状态，输出 \(V_\phi(s_t)\)。

### 6.3 Actor 输出和控制映射

每架无人机输出四维有界动作：

\[
a_i=(a_{ix},a_{iy},a_{iz},a_{i\psi})\in[-1,1]^4.
\]

启用 guidance 时，前三维映射为残差速度：

\[
v_i^{res}
=[0.5a_{ix},\;0.5a_{iy},\;0.3a_{iz}]\;m/s,
\]

偏航残差为：

\[
\dot\psi_i^{res}=0.2a_{i\psi}\;rad/s.
\]

引导器在远场以约 \(2.0\,m/s\) 巡航，在 \(3\,m\) 内制动，进入 \(0.5\,m\) 近场后将速度降低到约 \(0.2\,m/s\)。最终速度指令为：

\[
v_i^{req}=v^{guide}+v_i^{form}+v_i^{res},
\]

其中：

\[
v_i^{form}=k_p e_i^{form}-k_v(v_i-v_c).
\]

速度指令经过速度/加速度限幅，再由 Lee 控制器转换为姿态、推力和旋翼控制量。零残差动作表示“不额外修正 guidance”，不是关闭电机。

### 6.4 奖励函数

每步环境标量奖励复制给四架无人机：

\[
r_{i,t}=r_t.
\]

令预捕获点距离为：

\[
d_t=\|p_t^{stage}-c_t\|,
\]

距离进度奖励为：

\[
r_t^{progress}
=w_p\,clip(d_{t-1}-d_t,-\delta_d,\delta_d),
\]

当前约为 \(w_p=8\)、\(\delta_d=0.05\)。

持续性奖励采用“理想状态为零、偏离产生负代价”的形式：

\[
r_t^{vel}=-w_v\|v_c-v^{guide}\|^2,
\]

\[
r_t^{form}
=-w_f\frac{1}{K}\sum_i\|e_i^{form}\|^2,
\]

\[
r_t^{tilt}=-w_n(1-n_z)^2,
\]

\[
r_t^{conn}
=-w_c[
(e_{att}/\sigma_a)^2+
(e_{virtual}/\sigma_v)^2],
\]

\[
r_t^{res}
=-w_a\frac{1}{K}\sum_i\|v_i^{res}\|^2,
\qquad
r_t^{smooth}=-w_s\|a_t-a_{t-1}\|^2,
\]

\[
r_t^{time}=-0.01.
\]

释放和捕获阶段额外惩罚目标平面误差、法向间隙误差和相对速度：

\[
r_t^{phase}
=-(w_c e_{planar}^2+w_g e_{gap}^2+w_v v_{rel}^2).
\]

总奖励可表示为：

\[
r_t=
r_t^{progress}+r_t^{vel}+r_t^{form}+r_t^{tilt}
+r_t^{conn}+r_t^{res}+r_t^{smooth}
+r_t^{time}+r_t^{phase}+r_t^{event}.
\]

有效入网奖励约为 \(+10\)，稳定承载成功奖励约为 \(+30\)，漏捕、掉落、越界和安全失败约为 \(-30\)。进入 RELEASED/CAPTURED 后，应移除继续接近预捕获点的进度奖励，避免策略冲过目标。

### 6.5 终止和 MAPPO 目标

安全终止包括非有限物理量、位置/速度越界，以及：

\[
\max_i e_i^{att}>0.25
\quad\text{或}\quad
e_{virtual}^{max}>0.40.
\]

approach 阶段需要连续约 32 步满足接近、姿态和速度条件；完整捕获阶段还需要连续约 125 步（约 2 秒）满足承载稳定条件。

MAPPO 使用折扣回报：

\[
G_t=\sum_{l\ge0}\gamma^l r_{t+l},
\]

TD 误差和 GAE 为：

\[
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),
\]

\[
A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}.
\]

当前配置应确保 gamma=0.995、gae_lambda、entropy_coef=0.01、初始动作标准差 0.25 和最小标准差 0.08 真正传入 MAPPO。

## 7. 训练与验收

```bash
python train.py \
  algo=mappo_netcapture \
  task=NetCapture/NetCaptureCloth \
  task.domain_randomization.enabled=false \
  task.curriculum.manual_stage=-1 \
  task.curriculum.promotion.mode=performance \
  task.curriculum.export.enabled=true \
  task.env.num_envs=32 \
  total_frames=94_000_000 \
  eval_interval=250 \
  save_interval=250 \
  headless=true \
  record_video=true \
  viewer.resolution="[1920,1080]" \
  wandb.mode=offline \
  wandb.run_name=NetCaptureCloth-residual-static-target
```

纯张量回归测试：

```bash
python scripts/test/test_netcapture_capture_contract.py
python scripts/test/test_netcapture_learning_contract.py
```

Isaac GPU 物理验收重点：

- 平衡模板连续 reset 100 次保持有限。
- 零残差空网保持 10 秒，网心漂移 `<0.15 m`、速度 `<0.10 m/s`。
- 预装目标后相对速度 `<0.20 m/s`，不触发连接或安全终止。
- 仅使用确定性引导器时，32 个固定场景到达成功率至少 `90%`，10 m 到达时间 `<9 s`，进入 0.5 m 时速度 `<0.25 m/s`。
- 1–2M 帧内网心距离应持续下降，标准差保持 `>=0.08`，视频应先出现平移和制动，而不是原地悬停。

可使用下列命令执行平衡 reset、空网保持和预装载荷回归测试：

```bash
python scripts/test/test_net_capture_cloth_scene.py \
  --resets 100 --steps 625 --no-video --lee-hover --assert-equilibrium

python scripts/test/test_net_capture_cloth_scene.py \
  --steps 625 --no-video --lee-hover --preloaded --assert-loaded

python train.py \
  algo=mappo_netcapture task=NetCapture/NetCaptureCloth \
  task.curriculum.manual_stage=0 task.env.num_envs=32 \
  eval_only=true record_video=false headless=true wandb.mode=disabled
```

由于控制语义、观测维度和奖励定义都已改变，不应续训旧的 stage 0 checkpoint，必须从新策略开始。
