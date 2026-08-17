# NetCaptureCloth 强化学习输入、输出与奖励函数

本文按当前 `net_capture.py`、`net_capture_cloth.py`、`capture.py` 和任务 YAML 描述实际
训练接口。当前 `backend=articulation_tree`，不是 Isaac Sim 粒子布料。

## 1. 状态与物理量

并行环境数为 \(N\)，无人机数为 \(K=4\)，网格为 \(6\times6\)。网心与速度：

\[
c=\frac1{36}\sum_{j=1}^{36}p_j,\qquad v_c=\frac1{36}\sum_{j=1}^{36}v_j.
\]

网面法向量由角点方向计算：
\[
a=p_{01}-p_{00},\quad b=p_{10}-p_{00},\quad n=normalize(b\times a).
\]
目标位置、速度为 \(p^T,v^T\)，第 \(i\) 架无人机状态为 \(p_i,v_i,\psi_i\)。

连接采用软弹簧阻尼：
\[
F_i^{att}=k_a(q_i^{corner}-q_i^{rope})+d_a(u_i^{corner}-u_i^{rope}),
\]
再裁剪到最大力；当前典型参数为 \(k_a=20,d_a=0.5,F_{max}=2\)。虚拟网边也采用同类
力模型。因此 `attachment_error` 是软耦合的几何残差，不是硬约束误差。

## 2. Actor 输入

第 \(i\) 架无人机的局部观测记为 \(o_i\)，由 TensorDict 字段展平得到，主要包括：

\[
o_i=[o_i^{self},o_i^{others},o_i^{net},o_i^{target},o_i^{guide},
o_i^{connection},o_i^{command}].
\]

其中：

\[
o_i^{self}=[c-p_i,\;s_i^{drone},\;onehot(i)],
\]
\[
o_i^{others}=[p_j-p_i,\|p_j-p_i\|,s_j^{drone}]_{j\ne i},
\]
\[
o_i^{net}=[c-p_i,v_c,n],
\]
\[
o_i^{target}=[p^T-p_i,v^T,onehot(phase)],
\]
\[
o_i^{guide}=[p^{stage}-c,v^{guide},e_i^{form},q_{release},q_{hold}],
\]
\[
o_i^{connection}=[q_i^{corner}-q_i^{rope},\|q_i^{corner}-q_i^{rope}\|,
e_{virtual}^{max}],
\]
\[
o_i^{command}=[p_i^{cmd}-p_i,v_i^{cmd},\psi_i^{cmd}].
\]

这里 \(p^{stage}\) 是目标预捕获点，\(e_i^{form}) 是相对网心的编队误差，`phase` 通常
采用 SUPPORTED、RELEASED、CAPTURED、MISSED、DROPPED 的 one-hot 编码；计数进度用于表示
释放/承载保持进度。集中式 critic 接收所有无人机、网、目标、连接和控制指令状态，输出
标量 \(V_\phi(s_t)\)。

## 3. Actor 输出与控制映射

每架无人机输出四维归一化动作：
\[
a_i=(a_{ix},a_{iy},a_{iz},a_{i\psi})\in[-1,1]^4.
\]
启用 guidance 时，前三维是残差速度：
\[
v_i^{res}=[0.5a_{ix},0.5a_{iy},0.3a_{iz}]\;m/s,
\qquad \dot\psi_i^{res}=0.2a_{i\psi}\;rad/s.
\]

公共引导器朝预捕获点移动：远场速度约 2 m/s，距离 3 m 开始制动，近场速度约 0.2 m/s；
RELEASED 阶段保持水平居中并上兜，CAPTURED 阶段公共速度归零。无人机编队反馈为
\[
v_i^{form}=k_p e_i^{form}-k_v(v_i-v_c).
\]
最终指令为
\[
v_i^{req}=v^{guide}+v_i^{form}+v_i^{res},
\]
再经过速度、加速度限幅和 Lee 控制器，输出电机推力/姿态控制量。竖直前馈补偿网和捕获
物质量，零残差动作表示“由 guidance 与 Lee 控制器维持当前位置/任务运动”。

## 4. 奖励函数

每步环境标量奖励复制给四架无人机：\(r_{i,t}=r_t\)。令
\(d_t=\|p^{stage}_t-c_t\|\)，距离进度为
\[
r_t^{progress}=w_p\,clip(d_{t-1}-d_t,-\delta_d,\delta_d),
\]
代码当前使用约 \(w_p=8,\delta_d=0.05\)。持续性奖励以“理想状态为零、偏离为负”为原则：
\[
r_t^{vel}=-w_v\|v_c-v^{guide}\|^2,
\]
\[
r_t^{form}=-w_f\frac1K\sum_i\|e_i^{form}\|^2,
\]
\[
r_t^{tilt}=-w_n(1-n_z)^2,
\]
\[
r_t^{conn}=-w_c[(e_{att}/\sigma_a)^2+(e_{virtual}/\sigma_v)^2],
\]
\[
r_t^{res}=-w_a\frac1K\sum_i\|v_i^{res}\|^2,\qquad
r_t^{smooth}=-w_s\|a_t-a_{t-1}\|^2,
\]
\[
r_t^{time}=-0.01.
\]

释放/捕获阶段还惩罚目标平面误差、法向间隙误差和相对速度：
\[
r_t^{phase}=-(w_p^ce_{planar}^2+w_ge_{gap}^2+w_rv_{rel}^2).
\]
最终奖励可写成
\[
r_t=r_t^{progress}+r_t^{vel}+r_t^{form}+r_t^{tilt}+r_t^{conn}
+r_t^{res}+r_t^{smooth}+r_t^{time}+r_t^{phase}+r_t^{event}.
\]

有效入网、稳定承载成功分别提供约 \(+10,+30\)；漏捕、掉落、越界或安全终止提供约
\(-30\)。进入 RELEASED/CAPTURED 后应移除继续接近预捕获点的进度奖励，避免策略冲过目标。

## 5. 终止、成功与课程

安全终止条件包括非有限物理量、位置/速度越界、
\[
\max_i e_i^{att}>0.25\quad\text{或}\quad e_{virtual}^{max}>0.40.
\]
approach 阶段在平面误差、法向间隙、网心速度和法向朝向均达标并连续保持约 32 步后成功；
完整捕获阶段还要求释放后目标相对速度、平面误差和承载稳定性连续约 125 步（约 2 秒）。
课程包含 `approach`、`near_capture`、`full_capture` 三阶段，晋级保留 actor 但应恢复探索
标准差并重置 value normalizer。

## 6. MAPPO 参数与检查重点

折扣回报和 GAE 为
\[
G_t=\sum_{l\ge0}\gamma^l r_{t+l},\qquad
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),
\]
\[
A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}.
\]
训练配置应真实传入 `gamma=0.995`、`gae_lambda`、`entropy_coef=0.01`、初始动作标准差
`0.25` 和最小标准差 `0.08`。排查时同时观察距离、巡航速度/对齐、近场速度、动作饱和、
attachment/virtual-edge 瞬时最大值和 safety_failure，不能只看总 reward 或单个视频。
