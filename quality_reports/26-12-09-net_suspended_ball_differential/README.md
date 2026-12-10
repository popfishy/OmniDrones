# DifferentialUAV 四机柔性绳网承接悬挂惰性球

采用 Isaac Sim 4.1.0，在与基线相同的室内场景中运行四架 `DifferentialUAV`、四根分节吊索和 6 × 6 节点网。试球质量 40 g、半径 0.13 m，球心初始位置 `(0, 0, 3.25) m`，固定悬点 `(0, 0, 6.50) m`。球全程受重力。单向悬绳的候选张力超过 0.45 N 时撤去绳力，球的状态继续积分。球网接触沿用局部三角面与单向反力模型。 [Hummingbird 基线](../26-12-07-net_suspended_ball/README.md) · [自研机配置](../../cfg/task/NetSuspendedBallDifferential.yaml)

## 换机与对照

从自研 USD 读取约 2.00 kg 的机身及旋翼总质量、质心和旋翼位置，重算 Lee 力矩分配。复用 0.26 m 机体及桨盘包络、停用 USD 原有单旋翼速度驱动，并用 1.8 s 五次函数过渡启动高度。由归档基线直接换机时，4 个开发回合均接触并断绳，只有 3 个符合断裂归因，0 个完成终点恢复。取消网心平面反馈后，6 个开发回合均完成承托，原 14 s 时标下仍未确认恢复。保持接触段参考，延长后段时标至 16 s 后，同组 6/6 完整通过。全套使用 Lee 零残差。 [原样换机](development/baseline/episodes.csv) · [调参前轨迹](development/baseline_trace/trace.csv) · [14 s 开发回合](development/trim-default/episodes.csv) · [16 s 开发回合](development/trim-long/episodes.csv)

静止悬挂和偏离试球的飞越中，悬绳保持约 0.3924 N，球心高度保持 3.25 m。偏离对照在正式 20 个起点均无有效接触、无断绳。空网飞越代表回合的爬升峰值为 1.45 m/s，拟合网面峰值倾角为 20.28°，终止时网心位置误差为 0.042 m、网心速度为 0.040 m/s。等高与独立倾转基线在同一组起点均为 20/20，首次接触前拟合网面倾角均值分别为 2.44° 和 18.58°，终点恢复确认中位时间分别为 14.85 s 和 14.79 s。 [静止遥测](development/static/trace.csv) · [空网飞越遥测](video/no_contact/trace.csv) · [等高对照](holdout/equal/episodes.csv)

## 控制变量与验收

网心采用分段五次多项式，节点给出位置、速度和加速度。独立姿态时程通过四机编队偏移及其速度、加速度生成各机参考。横向 S 形在接近段加入转折点，和直进组合组使用相同的中间关键位置、速度、加速度及姿态参考。候选轨迹在生成阶段检查前向单调性、竖直范围、名义机间距和天花板净空，再通过开发回合的绳端偏差和执行器遥测评价。原 `speed6` 曲线因参考发生反向而被筛除，正式 `speed6` 的拉升半时长为 0.75 s，终点前移至 x = 5.0 m。该组与 `speed5` 的差异同时包含时标和终点调整。 [轨迹实现](../../omni_drones/envs/transport/suspended_ball_trajectory.py) · [冻结工况参数](frozen.json)

首次有效接触要求力的模至少为 0.04 N。报告以施加该步力前的状态为接触速度和角度。网面倾角来自 36 个节点对 `z = ax + by + c` 的最小二乘拟合，局部角来自触球三角面。全局俯仰和滚转另以四角法向记录。断绳归因要求此前最近两步内存在有效接触。球心投影保持在网角围成的区域内，向上接触力至少 0.10 N 且连续 0.50 s，随网运输至少 2 m。恢复沿用原位置、网心速度、球网相对速度和网面倾角阈值。最小机距为 0.60 m，2 s 后绳端偏差上限为 0.12 m，天花板净空须为正。 [全部事件时序](events.csv) · [指标汇总](comparison.json)

## 20 个配对起点的留出结果

所有 18 个冻结工况使用 `99700–99719`，共 360 个回合。表中速度与角度是各组所有发生有效接触回合的均值。可靠档按名义步长 1/62 s 下至少 18/20 完整通过判断。

| 工况 | 整体速度 m/s | 竖直速度 m/s | 航迹仰角 | 网面拟合倾角 | 完整通过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 换机基线 | 1.991 | 1.402 | 44.75° | 18.58° | 20/20 |
| 速度档 `speed5` | 2.917 | 2.166 | 47.93° | 18.77° | 20/20 |
| 邻近速度档 `speed6` | 3.278 | 2.552 | 51.11° | 19.24° | 0/20 |
| 仰角档 `climb3` | 1.993 | 1.670 | 56.91° | 18.57° | 20/20 |
| 独立滚转组 `roll2` | 2.003 | 1.425 | 45.36° | 30.61° | 20/20 |
| 组合组 `combined2` | 2.445 | 1.852 | 49.26° | 29.62° | 20/20 |
| 同关键状态 S 形组 | 2.572 | 1.938 | 48.89° | 29.21° | 0/20 |
| 组合 27° 俯仰指令 | 2.440 | 1.849 | 49.28° | 32.58° | 18/20 |
| 组合 28° 俯仰指令 | 2.442 | 1.855 | 49.42° | 33.62° | 11/20 |
| 同时继续提高速度和倾角 `combined3` | 2.661 | 2.072 | 51.16° | 33.92° | 0/20 |

`speed5` 在 20 个起点上实现 2.912–2.923 m/s 总速度、1.947–1.962 m/s 水平速度、2.161–2.173 m/s 竖直速度、47.79°–48.10° 航迹仰角和 18.51°–19.07° 网面倾角。名义步长下，整体速度和竖直速度的单回合最高成功值分别是 2.923 和 2.173 m/s，均为起点 `99704`。航迹仰角的最高单次成功值为 `climb3` 的 57.05°，起点 `99714`。`speed6` 的 20 个回合均完成承托和终点恢复，最终均因飞行期绳端峰值约 0.145–0.152 m 未达完整验收。该组峰值归一化电机转速低于 0.80，天花板最小净空约 0.618 m。 [速度通过档](holdout/speed5/episodes.csv) · [速度失效档](holdout/speed6/episodes.csv) · [仰角组](holdout/climb3/episodes.csv)

组合 27° 档的 18 个成功回合覆盖总速度 2.430–2.445 m/s、水平速度 1.581–1.602 m/s、竖直速度 1.842–1.855 m/s、航迹仰角 49.07°–49.56°、拟合网面倾角 32.46°–32.65°。网面倾角最高单次成功为邻近 28° 档的 33.65°，起点 `99713`。两档均有 20 次接触及实际断绳，连续承托分别为 18 和 11 次。全部 9 个 28° 档失败回合最终掉球，其中 5 个回合的断绳未达到两步接触归因判据。同关键状态的 S 形工况在爬升前后出现更高绳端偏差，最早超限项为绳端偏差，实际接触状态也与直进组存在偏差。 [27° 组](holdout/combined_pitch27/episodes.csv) · [28° 组](holdout/combined_pitch28/episodes.csv) · [S 形组](holdout/combined2_s_matched/episodes.csv) · [速度与角度联合图](boundary.png)

## 物理步长敏感性

细步长用 8 ms，断裂归因窗口取四步以保持约 32 ms。匹配同一起点的代表回合中，速度通过档 `speed5` 和组合 `combined2` 在两种步长均完整通过。`speed6` 在细步长仍因绳端偏差失败。27° 样例由成功变为掉球，28° 样例在两种步长均掉球。下表的接触间隔是最近一次有效接触到断绳的时间。

| 工况／种子 | 名义步长 → 8 ms | 峰值球网压入 mm | 接触间隔 ms |
| --- | --- | ---: | ---: |
| `combined2` / 97120 | 通过 → 通过 | 17.97 → 27.36 | 16.13 → 8.00 |
| `speed5` / 97120 | 通过 → 通过 | 39.12 → 35.86 | 16.13 → 8.00 |
| 组合 27° / 97120 | 通过 → 掉球 | 22.22 → 31.83 | 16.13 → 24.00 |
| 组合 28° / 99704 | 掉球 → 掉球 | 30.32 → 38.94 | 16.13 → 32.00 |

接触力、悬绳张力和压入深度是模型量。27° 档达到名义步长的留出验收线，其代表结果对接触离散化敏感。8 ms 复测覆盖单回合，尚无整组通过率。 [细步长速度通过](fine/speed5/events.png) · [细步长组合通过](fine/combined2/events.png) · [27° 细步长失效](fine/combined_pitch27/events.png)

## 回放与复现

所有视频均为原生 1920 × 1080、24.8 fps，运动段 0.8 倍速，首尾约各停留 2 s、4 s。参考和实测轨迹在左下角，独立绘制每根吊索，桨叶由等效电机转速驱动。录像逐帧索引记录在各回合的 `summary.json`，最后一帧对应实际终止步。

| 工况 | 录像 | 参考及力学数据 |
| --- | --- | --- |
| 换机基线 | [完整回放](video/baseline/episode.mp4) | [接触时序](video/baseline/events.png) |
| 最高通过速度档 | [完整回放](video/speed5/episode.mp4) | [四机参考](video/speed5/reference.csv) · [接触时序](video/speed5/events.png) |
| 最高可靠倾角档，名义步长 | [完整回放](video/combined_pitch27/episode.mp4) | [四机参考](video/combined_pitch27/reference.csv) · [接触时序](video/combined_pitch27/events.png) |
| 相邻失败档 | [28° 掉球](video/combined_pitch28/episode.mp4) | [接触时序](video/combined_pitch28/events.png) |
| 无接触对照 | [完整回放](video/no_contact/episode.mp4) | [悬绳与球逐步数据](video/no_contact/trace.csv) |

```bash
conda activate sim
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
src=quality_reports/26-12-09-net_suspended_ball_differential
mkdir -p outputs
out=$(mktemp -d "$PWD/outputs/suspended-boundary-XXXXXX")
python scripts/test/test_suspended_ball_physics.py
python scripts/eval_net_suspended_ball.py "$out/development/static" --airframe differential --static
python scripts/run_suspended_ball_boundary.py "$src/frozen.json" "$out/holdout" --batch 20 --seed 99700
python scripts/run_suspended_ball_boundary.py "$src/frozen.json" "$out/video" --seed 97120 --video \
  --case baseline --case combined2 --case combined3 --case combined_pitch27 --case speed5 --case no_contact
python scripts/run_suspended_ball_boundary.py "$src/frozen.json" "$out/video" --seed 99704 --video --case combined_pitch28
python scripts/run_suspended_ball_boundary.py "$src/frozen.json" "$out/fine" --seed 97120 --fine \
  --case combined2 --case combined3 --case combined_pitch27 --case speed5 --case speed6
python scripts/run_suspended_ball_boundary.py "$src/frozen.json" "$out/fine" --seed 99704 --fine --case combined_pitch28
python scripts/report_suspended_ball_boundary.py "$out"
```
