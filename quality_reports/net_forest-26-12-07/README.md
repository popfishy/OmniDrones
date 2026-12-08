# 四机柔性绳网携载 40 g 球的林间穿越

本实验在 `net_capture` 分支的 Isaac Sim 4.1.0 中运行。四架 Hummingbird 通过分节吊索携带 6 × 6 节点柔性网。40 g 球固定在网的近中心节点，其质量、质心偏移、惯量和几何包络计入仿真。柱林段长 28 m，横向边界间距 16 m。圆柱高度 5.9–7.1 m，整队允许的最高点为 5.4 m。所有组件越过出口后，编队继续到达终点并完整结束回合。 [任务配置](../../cfg/task/NetForestLoaded.yaml)

## 随机地图、规划和控制

圆柱使用分行随机布局，种子控制行纵向位置、开口横向位置和宽度、柱位、半径、高度及行间杂散柱。三档各冻结 20 张地图。开口范围为正式地图中各行最大自由开口的实测范围。转弯数以规划控制点序列的横向方向变化计。地图和参考轨迹的单位为米。 [低密度地图](maps/low/maps.json) · [中密度地图](maps/medium/maps.json) · [高密度地图](maps/high/maps.json)

| 难度 | 圆柱数 | 密度（根 / 100 m²） | 开口宽度（m） | 连续转弯数 | 留出地图种子 |
| --- | ---: | ---: | ---: | ---: | --- |
| 低 | 29–33 | 6.47–7.37 | 3.45–4.27 | 3 | 261101–261120 |
| 中 | 41–46 | 9.15–10.27 | 2.56–3.28 | 4 | 261201–261220 |
| 高 | 55–61 | 12.28–13.62 | 2.11–2.59 | 5 | 261301–261320 |

地图预筛首先检查开口宽度，再以整队压缩包络和留量膨胀障碍，检查沿纵向递进的格点连通性。规划在可通地图上用动态规划选择开口，五次空间样条平滑后复查曲率与整队包络，并独立调整未通过路线的各个通道控制点。规划包络参考已有展开约 1.83 m、收缩约 1.30 m、纵向约 1.84 m 的测量。横向队形在狭窄区前提前约 2.5 m 收缩，随后平滑展开。轨迹沿弧长分配时间，按曲率、通行余量、队形宽度和可用加速度限制速度，位置、速度、加速度和四机编队偏移分别导出。 [既有包络测量](../net_gate_formation-26-12-02/README.md) · [地图和时标生成器](../../omni_drones/envs/transport/forest_course.py) · [示例逐步参考](video/high/261301/reference.csv)

正式留出地图预筛拒绝为 0/60，冻结后的规划失败为 0/60。开发阶段曾出现格点连通但首轮五次样条在连续窄段净空不足的案例。本轮加入逐通道控制点优化后，保留原始筛选口径。评估器对冻结地图的规划失败会直接写入失败分母。 [高密度留出规划记录](holdout/high/fast_checked/planning.json)

场景沿用 Lee 位置控制器，零残差执行网心时标参考和四机队形参考。机体、每段吊索、网边和载荷分别计算包络，与各圆柱做相邻物理步扫掠检查。输出最小净空和首个碰撞组件及圆柱编号。重置帧只使用当前包络。冻结判据为最小净空 0.025 m、最小机距 0.60 m、飞行期绳端偏差不超过 0.12 m、启动期不超过 0.18 m，林区内滤波前向速度至少为 0.35 m/s。快速档平均前进速度验收线为 1.50 m/s，保守档为 0.80 m/s。通行时间从网心越过入口平面开始，到整队最后组件越过出口为止。平均前进速度按 28 m 除以该时长计算。 [整队扫掠实现](../../omni_drones/envs/transport/gate_geometry.py) · [验收与跟踪](../../omni_drones/envs/transport/net_forest.py)

## 留出结果

保守档与快速档共享地图、空间路径、起点和载荷。时间及平均速度取各组完整成功回合的平均值。

| 难度 | 保守档完整通过 | 保守档通行时间 / 平均前进速度 | 快速档完整通过 | 快速档通行时间 / 平均前进速度 | 快速档回放 |
| --- | ---: | --- | ---: | --- | --- |
| 低 | 20/20 | 24.80 s / 1.13 m/s | 20/20 | 12.19 s / 2.30 m/s | [视频](video/low/episode.mp4) · [曲线](video/low/tracking.png) |
| 中 | 20/20 | 25.56 s / 1.10 m/s | 20/20 | 12.59 s / 2.23 m/s | [视频](video/medium/episode.mp4) · [曲线](video/medium/tracking.png) |
| 高 | 20/20 | 27.82 s / 1.01 m/s | 19/20 | 14.79 s / 1.90 m/s | [视频](video/high/episode.mp4) · [曲线](video/high/tracking.png) |

高密度快速成功回合的平均前进速度范围为 1.62–2.20 m/s，实测三维速度峰值最高 2.84 m/s。最小扫掠净空为 0.065 m，最小机距 0.613 m，最大飞行绳端偏差 0.089 m。在两种时标共同成功的 19 张高密度地图上，平均通行时间从 27.79 s 降到 14.79 s，缩短 46.8%。 [快速逐回合](holdout/high/fast_checked/episodes.csv) · [保守逐回合](holdout/high/conservative/episodes.csv) · [全部汇总](comparison.json)

高密度快速档的实际速度限制来自种子 `261310` 的收缩段。零残差控制在约 7.89 s 首次低于 0.60 m 机距，最小值约 0.596 m，整队最终无碰柱穿过出口。冻结 MAPPO 对照同样 19/20，平均通行时间 14.79 s，同一地图首先违反机距判据。该结果支持沿用零残差控制作为本实验主方法。首轮高密度快速评估另记录到 `261313` 的初始吊索位姿异常，在首个物理步报越界。复测沿用原种子并校验重置后的有限状态、整队边界、起始碰撞和绳端偏差，该图随后通过。首轮数据保留供核查。 [机距失败回放](video/spacing_failure/episode.mp4) · [失败曲线](video/spacing_failure/tracking.png) · [冻结 MAPPO 数据](holdout/high/frozen_policy/episodes.csv) · [首轮数据](holdout/high/fast/episodes.csv)

视频使用随动机位，参考与实测路线放在左下角。运动段为 0.8 倍速，开头与结尾分别保留约 2 s 和 4 s。失败回放继续展示机距超限后的飞行，直到环境实际终止。接触记录采用保守扫掠包络，结果适用于本报告的柱林随机分布、预置固定载荷及已知地图条件。

## 复现

```bash
conda activate sim
out=quality_reports/net_forest-26-12-07
python scripts/test/test_net_forest.py
for level in low medium high; do
  case "$level" in low) seed=261101;; medium) seed=261201;; high) seed=261301;; esac
  python scripts/eval_net_forest.py "$out/reproduction/maps/$level" --difficulty "$level" --seed "$seed" --maps 20 --generate-only
  for speed in conservative fast; do
    python scripts/eval_net_forest.py "$out/reproduction/$level/$speed" --difficulty "$level" --speed "$speed" --map-file "$out/maps/$level/maps.json" --trace
  done
done
python scripts/eval_net_forest.py "$out/reproduction/high_mappo" --difficulty high --speed fast --map-file "$out/maps/high/maps.json" --checkpoint quality_reports/net_gate_maneuvers-26-12-04/training/loaded/checkpoint.pt --trace
python scripts/eval_net_forest.py "$out/reproduction/high_video" --difficulty high --speed fast --map-file "$out/maps/high/maps.json" --map-seed 261301 --video
python scripts/report_net_forest.py "$out"
```
