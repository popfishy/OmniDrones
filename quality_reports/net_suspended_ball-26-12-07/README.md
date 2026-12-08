# 四机柔性绳网悬挂惰性球的承接与载荷转移

实验在 Isaac Sim 4.1.0 中进行。四架 Hummingbird 携空网，在无柱形障碍的室内场景中飞向一个独立的 40 g 球。天花板悬点、球心初始位置与网心中间参考位置分别为 `(0, 0, 6.50)`、`(0, 0, 3.25)` 和 `(0, 0, 3.20)` m。球全程受重力，悬绳力由单向弹簧阻尼模型计算。在候选张力首次超过 0.45 N 的物理步，代码撤去悬绳力。球的位姿、线速度和角速度继续由仿真积分。 [任务配置](../../cfg/task/NetSuspendedBall.yaml) · [环境实现](../../omni_drones/envs/transport/net_suspended_ball.py)

接触面由实测的 6 × 6 网节点构成。对球到网片的最近距离计算单向法向力和切向摩擦，再用重心坐标把等值反向力分配给网节点。该方法以连续三角面近似网格，因此结果依赖网格、悬绳弹簧阻尼以及物理步长。报告中的接触力和候选张力是模型计算量。代表回合最大球面压入深度约 21 mm。发生接触后，球起初被抬升，悬绳短暂卸载至 0 N。球继续向前运动，随后悬绳重新拉紧并越过阈值。超过阈值的数值是撤力前的离散候选值。 [接触模型](../../omni_drones/envs/transport/suspended_ball_physics.py) · [代表回合逐步数据](video/success/trace.csv) · [含 36 个网节点坐标的逐步数据](development/local_mesh/trace.csv)

## 轨迹与等高对照

八字回放用 `43.8–45.3 s` 作为姿态量级参考，实测网面俯仰约 −9.0° 至 +11.1°、滚转约 +9.7° 至 +14.4°。`C20_short` 空网回放的 `9.8–11.0 s` 用于参考持续陡爬，原始网心竖直速度约 1.58–2.08 m/s。本实验采用独立的分段五次网心轨迹与平滑编队姿态时程，参考俯仰与滚转峰值分别为 12° 和 10°，高档中间关键状态为 `vx = 1.25 m/s`、`vz = 1.40 m/s`。初始高度、姿态、长宽和中间 p/v/a 可分别设置。球半径为 0.13 m，球心与网心关键点有 0.05 m 名义高差。接触由下垂网的实际局部三角面决定。 [八字遥测](../net_gate_maneuvers-26-12-04/video/loaded/figure_eight_reduced/zero/video_95100_trace.csv) · [陡爬遥测](../net_gate_vertical-26-12-04/video/C20_short/empty/zero/video_99000_trace.csv) · [关键状态和系数](video/success/trajectory.json) · [网心及四机逐步参考](video/success/reference.csv)

在开发种子 97120 下依次验证 0.6、1.0、1.4 m/s 参考爬升档。以实测 `vx ≥ 0.70 m/s`、`vz ≥ 0.8 × 目标` 且网面俯仰、滚转均至少 +4° 为描述性条件，从逐步遥测计算最长连续共同满足时长，分别约 0.61、0.58、0.55 s。低档在最近有效接触结束约 0.097 s 后超过阈值，按最近接触的证据条件记为未确认由接触引发。1.0 与 1.4 m/s 开发回合均完整通过。 [0.6 m/s](development/final06/trace.csv) · [1.0 m/s](development/final10/trace.csv) · [1.4 m/s](development/final14_verified/trace.csv)

## 冻结判据及结果

正式留出使用 `99600–99619`，20 个独立起点共享同一球初始状态，两组采用相同网心参考、Lee 控制器和零残差。有效接触的模型合力至少 0.04 N。把断裂前最近两步内的明确接触作为保守的归因证据，悬绳断裂本身只看张力。承托要求球心投影在四角围成的区域内，向上接触力至少 0.10 N，连续至少 0.50 s，并继续运输至少 2 m。终点连续 0.25 s 满足终点位置误差 ≤ 0.30 m、网心速度 ≤ 0.30 m/s、球与网心相对速度 ≤ 0.35 m/s、网面倾角 ≤ 12°，并保持承托。飞行段绳端偏差上限为 0.12 m，最小机间距为 0.60 m。 [冻结配置](holdout/final14/config.yaml)

| 工况 | 有效接触 | 接触后断裂 | 持续承托 | 恢复 | 完整通过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.4 m/s 参考爬升，独立俯仰和滚转 | 20/20 | 20/20 | 20/20 | 20/20 | **20/20** |
| 同一平移参考，等高编队 | 20/20 | 20/20 | 20/20 | 18/20 | **18/20** |

独立姿态组的接触前向速度为 1.309–1.319 m/s、竖直速度为 1.380–1.383 m/s。首次有效接触约 8.68 s，断裂约在 9.76–9.77 s，断裂后的运输距离为 3.06–3.47 m。最小实测天花板净空为 0.761 m，最小机距为 1.160 m，最大飞行绳端偏差为 0.114 m。等高组两次超时均已达成断裂与承托。由于独立姿态组的主验收无可重复的失败，本轮采用 Lee 零残差作为正式方法。 [独立姿态逐回合 CSV](holdout/final14/episodes.csv) · [等高逐回合 CSV](holdout/equal14/episodes.csv)

- 静止悬挂和无接触飞越中，悬绳张力保持约 0.3924 N，球保持原位，悬绳完整。 [静止悬挂](development/static/trace.csv) · [无接触回放](video/no_contact/episode.mp4)
- 成功代表回合从 `99600` 起点运行。最终球依然受到网的接触支撑，终点恢复通过。渲染复跑的终止时刻可在同目录逐步数据中核查。 [成功回放](video/success/episode.mp4) · [逐步遥测](video/success/trace.csv)
- 将网心中间关键状态的高度由 3.20 m 提至 3.36 m，仍发生断裂、承托和恢复，但绳端偏差超过 0.12 m，正式结果为失败。 [失败回放](video/challenge/episode.mp4) · [逐步遥测](video/challenge/trace.csv)

三段回放均以 Isaac Sim 原生 1920 × 1080 重新渲染，输出为 H.264、24.8 帧/s，保留 0.8 倍速及首尾停留。旧版的 Z 字形来自 `DebugDraw.plot()` 将四个机体坐标依次绘成折线。新版直接显示机体和球的模型，并按各自的端点绘制四根吊索及网格。 [录像脚本](../../scripts/eval_net_suspended_ball.py)

## 复现

```bash
conda activate sim
out=quality_reports/net_suspended_ball-26-12-07
python scripts/test/test_suspended_ball_physics.py
python scripts/eval_net_suspended_ball.py "$out/replication/static" --static
python scripts/eval_net_suspended_ball.py "$out/replication/tilted" --batch 20 --seed 99600 --override trajectory.mid_vz_m_s=1.4
python scripts/eval_net_suspended_ball.py "$out/replication/equal" --batch 20 --seed 99600 --override trajectory.mid_vz_m_s=1.4 --override trajectory.pitch_deg=0 --override trajectory.roll_deg=0
python scripts/eval_net_suspended_ball.py "$out/replication/video" --video --seed 99600 --override trajectory.mid_vz_m_s=1.4
python scripts/eval_net_suspended_ball.py "$out/replication/no_contact" --video --override trajectory.mid_vz_m_s=1.4 --override trajectory.mid_y_m=1.7
python scripts/eval_net_suspended_ball.py "$out/replication/challenge" --video --override trajectory.mid_vz_m_s=1.4 --override trajectory.mid_height_m=3.36
```
