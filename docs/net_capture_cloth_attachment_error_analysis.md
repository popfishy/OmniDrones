# NetCaptureCloth `attachment_error` 分析与处理建议

## 1. 现象与判定含义

续训 `checkpoint_9216000.pt` 的评估中出现：

```text
success=0.281, safety_failure=0.719,
attachment_error=0.113, virtual_edge_error=0.039
reasons={'attachment_error': 1}
```

`failure` 与 `safety_failure` 是两个独立统计量，因此 `failure=0` 不能说明没有安全终止。
当前安全判定使用四个网角与四个绳端的瞬时最大几何误差：

\[
e_i=\|q_i^{corner}-q_i^{rope}\|_2,\qquad
e_{att}^{max}=\max_i e_i.
\]

当 \(e_{att}^{max}>0.25\,m\) 时终止。训练日志中的 `attachment_error` 使用指数平滑，
近似为 \(\bar e_t=0.8\bar e_{t-1}+0.2e_t\)，所以平滑均值 0.113 与某一步瞬时最大值超过
0.25 可以同时成立。

## 2. 最可能的原因

1. **reset 瞬态不一致**：平衡状态分别恢复 root pose、joint pose 后，PhysX 需要重新求解；
   如果缓存状态不完全一致，reset 后第一个 physics step 就可能拉开绳端和网角。
2. **连接是软力而非硬约束**：耦合力为
   \[
   F=k_a(q_c-q_r)+d_a(v_c-v_r),
   \]
   并裁剪到 `attachment_max_force=2.0 N`。无人机相对速度较大时，有限力不能瞬间纠正误差。
3. **虚拟边偏软**：网格主要依靠有限刚度/阻尼的虚拟边保持形状；四机残差动作不同步时，
   网面会剪切、旋转，间接放大角点误差。
4. **残差动作过激**：评估中 `near_speed` 很高、`action_saturation` 仍明显，说明策略可能
   破坏 guidance 提供的公共速度和编队保持。
5. **派生几何量非有限**：网面法向量由叉积归一化，网面退化时可能出现 NaN，进而污染
   observation、reward、critic value 和 GAE。

## 3. 推荐排查顺序

### P0：先记录瞬时量

安全终止时打印 `env_id`、`progress_buf`、每根绳的 `e_i`、`attachment_error_max`、
`virtual_edge_error_max`、最大无人机/网节点速度和 reset 后步数。增加未平滑统计，避免只看
均值。重点区分“reset 后立即超限”和“控制若干步后超限”。

### P1：处理 reset settle window

恢复 root、joint、速度后，在零残差 Lee 控制和负载前馈下运行 16--32 个 physics steps；
settle 期间不执行策略动作，也不计安全失败。settle 后仍超限则报告缓存状态或物理参数不一致。

### P2：保护数值稳定性

所有方向向量使用
\[
safe\_normalize(x)=x/\max(\|x\|,10^{-6}).
\]
对法向量、目标误差、引导速度、编队误差、连接误差和所有 reward term 做 `isfinite` 检查；
终端 observation/reward 先替换为有限值再送入 MAPPO，避免单个坏环境污染整个 rollout。

### P3：小范围物理扫描

在 reset 稳定后，每次只改变一组参数，短跑 20--100k 帧：

```text
attachment_damping: 0.5 -> 1.0 -> 2.0
attachment_max_force: 2.0 -> 3.0
virtual_edge_damping: 0.2 -> 0.4
virtual_edge_max_force: 0.5 -> 0.8
solver position iterations: 16 -> 24
```

比较安全终止率、瞬时最大连接误差、网速和 staging 误差。不要同时大幅增加刚度与最大力，
否则可能引入高频约束振荡。

### P4：限制残差破坏性

物理稳定前先做保守对照：将残差速度缩放为 `[0.25, 0.25, 0.15] m/s`、偏航缩放为
`0.1 rad/s`，并将 actor/critic 学习率降至当前的 1/2--1/5。若安全终止明显下降，说明
主要问题是策略动作与柔性连接不匹配。

## 4. checkpoint 建议

`checkpoint_9216000.pt` 可保留为候选基线，但不能仅凭单个视频判定其多场景稳定。应先做
固定种子评估并修复 reset、连接稳定性和有限值保护，再决定是否继承 actor。若观测、奖励或
物理接口发生实质变化，应重置 critic、optimizer 和 value normalizer；安全终止率达到
60%--80% 时继续增加训练帧数不能替代这些修复。
