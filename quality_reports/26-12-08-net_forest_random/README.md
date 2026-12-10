# 四机柔性绳网携带预置载荷穿越二维随机柱林

在 `net_capture` 分支使用 Isaac Sim `4.1.0-rc.7+4.1.14801.71533b68.gl`，复用四架 Hummingbird、四根分节吊索、6 × 6 节点柔性绳网、固定在网近中心节点的 40 g 球和 Lee 控制器。比较三档随机柱林中几何约束、编队变形及通行时间。林区全长 28 m，侧界宽 9 m。圆柱高 5.85–6.80 m，整队上界为 5.40 m。 [新版配置](../../cfg/task/NetForestRandomLoaded.yaml) · [旧版分行实验](../26-12-07-net_forest/README.md)

## 开阔场测量与通道尺寸

在无柱场景中以 3 个收缩指令系数运行直行及固定机首方向的侧向转弯。每种组合以两个相反的起点偏移重复，计 12 个观测回合。组件包络覆盖旋翼、机体、各吊索节、网边及球。展开巡航宽度 1.766–1.777 m，纵向长度 1.784–1.800 m。在 0.60 收缩系数的稳定区间，宽度 1.290–1.320 m，纵向长度 1.755–1.770 m，绳端偏差 0.060–0.063 m。

| 收缩指令系数 | 回合数 | 全回合最小机间距 | 结果 |
| --- | ---: | ---: | --- |
| 0.55 | 4 | 0.596 m | 收缩瞬态低于 0.60 m 下限 |
| 0.60 | 4 | 0.660 m | 选作规划收缩指令 |
| 0.65 | 4 | 0.724 m | 保留作尺寸对照 |

0.60 系数下，从宽度指令开始收缩到实测宽度及机对距离首次达标约需 1.31 s、2.59 m，从展开指令开始到相应达标约需 2.29–2.31 s、4.21–4.25 m。测量转弯时，稳定收缩区间网心横向误差的绝对值最高约 0.041 m。规划以指令网心为原点，采用纵向 `[-0.85, 1.15] m`、横向半宽 0.725 m 的收缩外包络，另留每侧 0.035 m 净空。由收缩外包络与用于展开不可达判定的机体内核得到的有效横截面筛选区间为 **1.520–1.670 m**。通信、感知和球释放并未接入该实验，载荷与网节点绑定。 [12 次试验](measurement/trials.csv) · [逐步测量](measurement/samples.csv) · [测量设置](measurement/config.yaml)

## 随机布局、可达性与时标

圆柱位置和半径在二维平面抽样。中档加权抽取两处随机中心和倾斜方向的树簇，保留组间恢复空间。每次放柱同时检查整张场地的收缩构型前向连通性。实际航线在抽样结束后确定。地图文件记录每根柱的参数、候选种子的筛选原因，以及 Delaunay 邻接柱对的表面净距及第三柱遮挡状态。按固定机首方向下的纵向占用和横截面净宽筛选通道。相错的两根柱，其欧氏表面净距可以大于整队在该断面实际可用的横向跨度。边界参与形成的通道以柱体与场地侧界计算。

展开不可达证据使用四个机体内核圆盘，圆心相对四机质心位于 `(±0.60, ±0.60) m`，半径为 0.235 m。开阔场展开状态下，测得机体中心偏离上述位置最多约 0.045 m，留量后内核仍在用于碰撞检查的 0.29 m 机体包络内。只有格单元四角均在同一内核的碰撞域内，或整个单元落在边界外，才标为禁行。四连通的横向禁行带切断同一构型空间中的任意连续贯通路径。常规分辨率 0.10 m，求证不充分时细化至 0.05 m。结论适用于实验采用的近固定航向及测得的固定展开构型范围。相邻的离散屏障在 1.15 m 内合并计数。

收缩可达性使用独立的整队外包络。先求前向格点路径，再优化五次 B 样条，最后对连续样条进行 1 cm 采样和段间余量检查。沿弧长生成平滑时标，限制曲率对应的侧向加速度与纵向加速度。四机速度及加速度包括宽度偏移的解析一阶与二阶导数。按预测净空划定持续收缩段，预留 3.6 m 平滑过渡。相邻压缩要求之间不足 8.3 m 时合并持续收缩。场地宽、高及整队扫掠约束对所有方法相同。 [柱林生成与规划](../../omni_drones/envs/transport/random_forest_course.py) · [逐回合验收](../../scripts/eval_net_forest_random.py)

| 难度 | 柱数 / 100 m² 密度 | 必经瓶颈和实际调度 | 瓶颈最窄有效横截面 | 几何筛选候选数 |
| --- | --- | --- | --- | ---: |
| 低 | 24 / 9.52 | 每图 1 处获证必经段，局部路径可能额外收缩 | 1.583–1.657 m | 10,912 |
| 中 | 29–31 / 11.51–12.30 | 每图 2 处独立必经段，中间恢复到展开队形 | 1.574–1.652 m | 1,850 |
| 高 | 37 / 14.68 | 20 图共 23 处屏障，每图持续收缩 21.70–26.62 m，包含转弯或相邻屏障 | 1.599–1.651 m | 182 |

低、中、高三档拒绝率分别为 99.82%、98.92%、89.01%。低档扫描到初始候选数上限时取得 18 张，飞行评估前按原规则从下一连续种子补齐到 20 张。保留所有候选参数和拒绝原因。飞行评估未替换地图。新增横截面字段通过重新执行几何筛选核对，60 张原选地图及其样条系数均保持一致。 [低档地图与筛选](holdout/low/maps.json) · [中档地图与筛选](holdout/medium/maps.json) · [高档地图与筛选](holdout/high/maps.json)

## 飞行结果

每档使用 20 张留出地图。保守与快速方案共享地图、样条空间路线、初始化种子及载荷。通行计时从网心越过入口到整队尾端越过出口。速度按 28 m 除以该时长。完整通过要求整队与载荷通过出口、无碰撞或越界、扫掠净空不低于 0.025 m、机间距不低于 0.60 m、飞行绳端偏差不高于 0.12 m，并满足收缩和展开阈值。收缩以宽度不超过 1.40 m、两组横向机对距离均不超过 0.82 m 判定。展开以宽度至少 1.70 m、两组横向机对距离均至少 1.14 m 判定。形态保持确认时间 0.20 s。快速档冻结门槛为 1.50 m/s。

| 难度 | 保守档完整通过 | 快速档完整通过 | 快速档平均前进速度 | 配对平均通行时间，保守 → 快速 |
| --- | ---: | ---: | ---: | ---: |
| 低 | 20/20 | 20/20 | 1.794 m/s | 28.21 → 15.63 s |
| 中 | 20/20 | 20/20 | 1.723 m/s | 29.01 → 16.26 s |
| 高 | 20/20 | 20/20 | 1.658 m/s | 29.48 → 16.90 s |

高档快速的逐图平均前进速度为 1.603–1.726 m/s，最小扫掠净空 0.077 m，最小机间距 0.655 m，飞行期最大绳端偏差 0.093 m。与保守时标的配对通行时间相比，高档缩短约 42.7%。旧版高档快速达到 19/20，成功回合平均约 1.90 m/s，其行间开口为 2.11–2.59 m。新版换用随机二维连通性筛选，改变了场宽、柱间净空和变形持续距离，速度差异包含这些因素。Lee 零残差通过全部正式回合，本轮没有训练新的残差策略。 [配对统计](comparison.json) · [高档逐回合](holdout/high/fast/episodes.csv) · [高档逐瓶颈](holdout/high/fast/bottlenecks.csv) · [高档配对时间](holdout/high/paired_transit.csv)

低、中、高各选一张开发图进行三种队形对照，相同地图、起点、路径及时标下均观察到固定展开受阻、固定收缩通过物理约束但未达到展开要求、自适应完整通过。高档种子 `26122807` 的固定展开于 9.45 s 被扫掠检测判为接触（无人机索引 2、圆柱索引 35，均从 0 起计）。自适应回合在林区内整体最小宽度 1.239 m，整队离开出口时宽度 1.788 m，恢复确认距收缩段结束约 2.86 m。展开路线整体不可达的依据来自该地图的构型空间证据，同路飞行用于定位实际受阻位置。 [同图自适应遥测](development/high/adaptive-fast/episodes.csv) · [固定展开遥测](development/high/expanded-fast/episodes.csv) · [固定收缩遥测](development/high/compressed-fast/episodes.csv)

高档快速档的 23 个认证屏障中，按扫掠净空最小的时刻统计，7 个局部截面由两根柱限定，16 个由一根柱和场地侧界限定。数据表分别保存柱间表面净距与有效横截面宽度。报告的成功率以经过几何筛选、边界受限的地图为总体。

## 回放与复现

原生 1920 × 1080，24.8 fps，运动段约 0.8 倍速，首尾分别保留约 2 s 和 4 s。屏幕左下显示网心参考与实测轨迹。主视频采用圆柱剖视以便观察机体、吊索及绳网，碰撞几何保持 5.85–6.80 m 柱高。另保留全高圆柱版本。高档自适应剖视回放覆盖重置、进林、收缩、出林后重新展开和终点，并在终止步后继续记录 8 s 实际悬停。悬停单独归档，不计入飞行验收。高档固定展开对照片在首次碰柱终止时显示 `Contact - run ended`。 [高档成功片帧索引](video/high-adaptive-cutaway/video.json) · [终点悬停遥测](video/high-adaptive-cutaway/post_finish_trace.csv) · [固定展开终止记录](video/high-expanded-cutaway/episodes.csv)

| 回合 | 1080p 剖视回放 | 布局和遥测 |
| --- | --- | --- |
| 低档 `26121011` | [自适应](video/low-adaptive-cutaway/episode.mp4) | [地图](video/low-adaptive-cutaway/26121011/map.png) · [曲线](video/low-adaptive-cutaway/26121011/tracking.png) |
| 中档 `26121813` | [自适应](video/medium-adaptive-cutaway/episode.mp4) | [地图](video/medium-adaptive-cutaway/26121813/map.png) · [曲线](video/medium-adaptive-cutaway/26121813/tracking.png) |
| 高档 `26122807` | [自适应全程及终点悬停](video/high-adaptive-cutaway/episode.mp4) · [固定展开遇柱终止](video/high-expanded-cutaway/episode.mp4) | [地图](video/high-adaptive-cutaway/26122807/map.png) · [曲线](video/high-adaptive-cutaway/26122807/tracking.png) · [网心与四机参考 CSV](video/high-adaptive-cutaway/26122807/reference.csv) |

```bash
conda activate sim
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=quality_reports/26-12-08-net_forest_random
python scripts/measure_net_forest_random.py "$base/reproduction/measurement"
for spec in 'low 26210000' 'medium 26310000' 'high 26410000'; do
  read -r level seed <<< "$spec"
  python scripts/eval_net_forest_random.py "$base/reproduction/holdout/$level" \
    --difficulty "$level" --seed "$seed" --maps 20 --max-candidates 12000 --generate-only
  for speed in conservative fast; do
    python scripts/eval_net_forest_random.py "$base/reproduction/holdout/$level/$speed" \
      --difficulty "$level" --speed "$speed" --map-file "$base/holdout/$level/maps.json"
  done
done
for mode in expanded compressed; do
  python scripts/eval_net_forest_random.py "$base/reproduction/high-$mode" --difficulty high \
    --map-file "$base/development/high/maps.json" --speed fast --formation "$mode" --video
done
python scripts/eval_net_forest_random.py "$base/reproduction/high-adaptive" --difficulty high \
  --map-file "$base/development/high/maps.json" --speed fast --video --video-success-tail 8
python scripts/report_net_forest_random.py "$base"
```
