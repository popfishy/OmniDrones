# 四机柔性绳网三维轨迹课程

Isaac Sim 4.1.0。四架 Hummingbird 携带 6 × 6 柔性绳网。空网与预置 40 g 载荷使用相同的参考曲线。已有基线为 34.0 s、峰值参考速度 1.138 m/s。窄门和宽门净宽仍为 1.60 m 和 3.60 m。L1 和左起 S 弯沿用原门位，右起 S 弯把宽门移后 1.8 m，给整队收势留出距离。L3、L4 各自扩大机动区和宽门进场缓冲区。 [原基线](../26-12-04-net_gate_trajectory/README.md)

| 难度 | 参考轨迹 | 空网代表回合实测峰值速度 | 空网代表回合高度变化 | 视频 |
| --- | --- | ---: | ---: | --- |
| L1 | 波峰、波谷变速爬降 | 1.94–1.96 m/s | 1.04–1.20 m | [波峰](video/empty/crest/zero/episode_95100.mp4) · [波谷](video/empty/valley/zero/episode_95100.mp4) |
| L2 | 三维 S 弯，左右分别先转 | 2.52–2.82 m/s | 约 1.10 m | [左起](video/empty/s_left/zero/episode_95100.mp4) · [右起](video/empty/s_right/zero/episode_95100.mp4) |
| L3 | 连续反向转弯、爬升后俯冲拉平 | 3.24–3.35 m/s | 0.96–2.29 m | [反向转弯](video/empty/reversals/zero/episode_95100.mp4) · [俯冲拉平](video/empty/dive_recovery/zero/episode_95100.mp4) |
| L4 | 倾转爬升螺旋、空中 8 字 | 3.22–3.33 m/s | 1.38–1.80 m | [螺旋](video/empty/helix/zero/episode_95100.mp4) · [8 字](video/empty/figure_eight/zero/episode_95100.mp4) |

[全部空载及载球回放、完整通过计数](videos.md) · [匹配评估数据汇总](comparison.json) · [空载重置回归](regression/empty/reset.json) · [载球重置回归](regression/loaded/reset.json)

代表性的 L4 空网 8 字压力试验将参考滚转上限提高到 40°，实测峰值倾角约 51°，约 14.92 s 开始出现飞行绳端偏差超限，随后在进宽门前以失稳终止。载球标准 8 字的代表回合过了双门，峰值绳端偏差约 0.210 m，超过 0.12 m 的飞行验收线。已验证的载球螺旋和减速反向转弯均可完整通过。 [高倾角空网失稳](video/empty/figure_eight_stress/zero/episode_95100.mp4) · [标准载球 8 字超限](video/loaded/figure_eight/zero/episode_95100.mp4) · [载球螺旋](video/loaded/helix/zero/episode_95100.mp4) · [减速载球反向转弯](video/loaded/reversals_reduced/zero/episode_95100.mp4)

载球 8 字保留相同的空间曲线、误差阈值和姿态判据。速度上限 2.37 m/s、滚转参考上限 16° 时，20 回合都过门，但绳端偏差超限。降到 2.10 m/s 和 11.5° 后，20/20 完整通过。通过组实测峰值速度为 2.63–2.67 m/s，滚转峰值约 −12° 和 +14°，绳端最大偏差 0.107 m。 [20 回合数据](holdout/loaded/figure_eight_gentle/zero/holdout.csv) · [通过回放](video/loaded/figure_eight_gentle/zero/episode_95100.mp4)

## 策略对比

八条标准轨迹、两种载荷、三种控制方法共 960 个匹配留出回合。另有三组降速对照，共 60 个回合。1020 个回合均过双门。空网三种方法在八条标准曲线上都达到 18/20 验收线，其中标准 8 字的零残差、旧 MAPPO 和新 MAPPO 分别为 19/20、18/20、19/20。载球标准反向转弯和标准 8 字的三种方法均为 0/20，首因均为绳端偏差。载球左起 S 弯的零残差为 20/20，旧策略为 17/20，新策略为 5/20。后两组部分回合的恢复确认时间推迟约一个物理步，越过了宽门进场验收线。该工况完整通过率最高的是零残差。 [逐回合数据与视频索引](videos.md) · [载球左起 S 弯的新策略数据](holdout/loaded/s_left/new/holdout.csv)

## 算法与控制

门前后保留与门中心对齐的直线，机动区使用五次样条。生成器数值累计弧长并反解弧长参数，再用五次平滑速度分段及其积分安排加速、减速和再加速。网心位置、速度和加速度通过同一参考的链式法则计算。L3 与 L4 根据曲率和爬降速率设置每段局部限速，并沿程双向检查加减速距离。通过离线检查后，再用 Isaac Sim 整队逐步扫掠测量净空。

宽度独立收缩至 55%，整队退出窄门后再展开。L1、L2 固定航向。L3、L4 用路径切线方向作为参考航向，用有符号水平曲率生成网面滚转指令，竖向切线生成较小的俯仰指令。Lee 控制器接收各机位置、速度及加速度，队形偏移的导数以 1 ms 中心差分计算。实际网面法向量由网的四角估计。实际曲率由低通速度与差分加速度估算，低于 0.40 m/s 的样本剔除，P95 按 0.02 m⁻¹ 分箱。两侧机间距是同侧前后两架无人机在机动区的最小间距。

## 冻结验收与复现

各方法使用相同的 20 个留出起点，种子 95100–95119。完整通过线为 18/20。按序通过双门且全程无碰撞，净空至少 0.025 m、机间距至少 0.60 m、运行段沿参考切线速度至少 0.45 m/s。绳端偏差在起始阶段限 0.18 m，其后限 0.12 m。L1–L4 位置 RMSE 与峰值误差上限分别为 0.20/0.40、0.32/0.72、0.35/0.78、0.38/0.82 m。速度 RMSE 与峰值误差上限分别为 0.22/0.75、0.59/1.60、0.63/1.75、0.74/1.95 m/s。

机动区实际高度幅值至少达到参考的 68%，实测爬升和下降均超过 0.08 m/s，实际峰值速度达到参考的 86%。在宽门进场线前，横向偏差小于 0.25 m、实际网面倾角小于 9°的状态至少保持 0.24 s。L4 在参考滚转量至少 8° 的时段，超过 60% 样本实际滚转同向且达到参考幅值的 45%。爬升螺旋实测滚转至少一个方向超过 9°，8 字正负两个方向各超过 7°。各等级的开发数据、命令和失败日志在 `development/` 和 `exploratory/`。

```bash
conda activate sim
OUT="$PWD/quality_reports/26-12-04-net_gate_maneuvers"
python scripts/test/test_net_gate_maneuvers.py
python scripts/test/check_net_gate_trajectory_reset.py "$OUT/regression/empty/reset.json" --envs 4 --maneuver
python scripts/test/check_net_gate_trajectory_reset.py "$OUT/regression/loaded/reset.json" --envs 4 --maneuver --loaded
python scripts/run_net_gate_maneuvers.py "$OUT" --stage development
python scripts/run_net_gate_maneuvers.py "$OUT" --stage train
python scripts/run_net_gate_maneuvers.py "$OUT" --stage holdout --method zero --method old --method new
python scripts/run_net_gate_maneuvers.py "$OUT" --stage video
python scripts/run_net_gate_maneuvers.py "$OUT" --stage video --payload empty --kind helix --kind figure_eight --stress
for stage in holdout video; do
  python scripts/run_net_gate_maneuvers.py "$OUT" --stage "$stage" --payload loaded \
    --kind reversals --kind figure_eight --reduced-load-envelope
  python scripts/run_net_gate_maneuvers.py "$OUT" --stage "$stage" --payload loaded \
    --kind figure_eight --reduced-load-envelope --gentle-eight
done
python scripts/report_net_gate_maneuvers.py "$OUT"
```

课程按波峰、左起 S 弯、连续反向转弯和爬升螺旋，从原策略继续训练。训练使用轨迹种子 661，正式评估使用轨迹种子 183。波谷、右起 S 弯、俯冲拉平与 8 字在课程训练中留出。归档包括阶段训练曲线、指标、调用参数和每种载荷的最终选定检查点。完整 W&B 原始运行目录可由训练命令生成。

- 空网 MAPPO。 [阶段检查点](training/empty/checkpoint.pt) · [L1](training/empty/1_crest/curves.png) · [L2](training/empty/2_s_left/curves.png) · [L3](training/empty/3_reversals/curves.png) · [L4](training/empty/4_helix/curves.png)
- 载球 MAPPO。 [阶段检查点](training/loaded/checkpoint.pt) · [L1](training/loaded/1_crest/curves.png) · [L2](training/loaded/2_s_left/curves.png) · [L3](training/loaded/3_reversals/curves.png) · [L4](training/loaded/4_helix/curves.png)
