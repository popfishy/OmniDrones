# 二维随机柱林双机型回放与桨叶动画

在 Isaac Sim 4.1.0 中，用上一轮相同的低、中、高三张代表地图和起点，分别复现四架 Hummingbird 和四架 `DifferentialUAV` 携带预置 40 g 球的穿越。高档另保存同机型、同图的固定展开对照。原始 Hummingbird 留出实验与回放在旧目录。 [原柱林实验](../26-12-08-net_forest_random/README.md)

## 桨叶显示与动力学

每个物理步读取 16 个电机的带符号等效角速度 `throttle × MAX_ROT_VEL × direction`，并积分得到各桨叶相位。模型的可见网格绕旋翼中心的局部 Z 轴旋转，按转速叠加半透明的旋转模糊，以减弱 24.8 fps 播放下的采样混叠。渲染网格挂在机体下，剖视圆柱和桨叶模糊均只用于画面。推力和反扭矩由现有电机模型计算，通过 PhysX 施加到旋翼和机体。逐帧追溯用的电机转速以 `rad/s` 记录在各回合 `trace.csv` 中。 [桨叶显示实现](../../scripts/net_forest_rotor_visuals.py) · [电机模型](../../omni_drones/actuators/rotor_group.py)

`DifferentialUAV` 使用项目自研 USD。机器人资产目录中的文件与 `differential_uav/differential_uav.usd` 校验和一致。机身与四旋翼刚体合计约 2.00 kg。用 USD 质心和旋翼位置计算 Lee 控制器的力矩分配，停用该资产中单个旋翼原有的非零关节速度驱动。启动阶段渐变高度指令，减小预置载荷沉降时的绳端瞬态。包括摆过一整圈的桨叶在内，资产网格距机身原点的最大距离约为 0.250 m，碰撞评估采用 0.260 m 机体包络。 [DifferentialUAV 配置](../../cfg/task/NetForestRandomDifferential.yaml) · [载荷控制与机型校准](../../omni_drones/envs/transport/net_forest_random.py)

## 回放

| 工况 | Hummingbird 快速时标 | DifferentialUAV 保守时标 |
| --- | --- | --- |
| 低难 `26121011` | [自适应](hummingbird/low-adaptive/episode.mp4) | [自适应](differential/low-adaptive/episode.mp4) |
| 中难 `26121813` | [自适应](hummingbird/medium-adaptive/episode.mp4) | [自适应](differential/medium-adaptive/episode.mp4) |
| 高难 `26122807` | [自适应及终点悬停](hummingbird/high-adaptive/episode.mp4) · [固定展开对照](hummingbird/high-expanded/episode.mp4) | [自适应及终点悬停](differential/high-adaptive/episode.mp4) · [固定展开对照](differential/high-expanded/episode.mp4) |

原生 1920 × 1080，按约 0.8 倍速播放，轨迹小图在左下。成功回合录至实际终止。两段高难自适应另录 8 秒仿真悬停。固定展开对照片录到碰撞终止。本批自研机回放覆盖这三张代表地图，同期 60 张留出地图的统计对应 Hummingbird。

## 控制器和实时运行

上述柱林回放使用地图几何规划、沿程队形变换和 Lee 轨迹跟踪，MAPPO 残差为零。复现这些回合只需要任务配置和地图文件。悬球 MAPPO 使用另一个任务的输入和奖励定义，冻结检查点见其选模记录。 [柱林跟踪实现](../../omni_drones/envs/transport/net_forest.py) · [悬球原奖励选模](../26-12-09-net_suspended_ball_mappo_speed/selection/legacy/selection.json) · [悬球分阶段奖励选模](../26-12-09-net_suspended_ball_mappo_speed/selection/staged/selection.json)

在 Isaac Sim 主机的 Linux 图形桌面终端运行下列命令。评估脚本启动 Isaac Sim 窗口，从地图 JSON 搭建场景，重置四机绳网并自动运行一个回合。视口相机跟随绳网，终端和输出目录保存本次判定与逐步数据。若本机 Conda 环境混用 X11 动态库而出现 `xcb` 启动错误，可用下例的系统库设置重试。

```bash
conda activate sim
cd /home/yjq/OmniDrones
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libX11.so.6:/usr/lib/x86_64-linux-gnu/libX11-xcb.so.1:/usr/lib/x86_64-linux-gnu/libxcb.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
python scripts/eval_net_forest_random.py outputs/forest-differential-live \
  --airframe differential --difficulty high --speed conservative \
  --map-file quality_reports/26-12-08-net_forest_random/development/high/maps.json --gui
```

使用 `--map-file` 会读取该地图保存的规划样条。现场生成一张新图时，去掉 `--map-file`，指定 `--seed` 和 `--maps 1`。规划器会筛选候选圆柱布局，为通过筛选的地图生成并跟踪一条独立路线。下方命令保存视频和终点悬停，供对比原回放。

```bash
conda activate sim
root=quality_reports/26-12-08-net_forest_random_rotors/reproduction
maps=quality_reports/26-12-08-net_forest_random/development
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/eval_net_forest_random.py \
  "$root/differential-high" --airframe differential --difficulty high --speed conservative \
  --map-file "$maps/high/maps.json" --video --video-success-tail 8
```

## DifferentialUAV 跨地图复核（2026-12-10）

使用 Isaac Sim 4.1.0、Lee 零残差与保守时标复跑原低、中、高各 20 张留出图，三档均完整通过 20/20，林区平均前进速度分别为 0.994、0.965、0.950 m/s。每张图读取各自的预规划样条。另从种子 26991000 开始随机生成并筛选，接受高难图 26991006，完成规划、收缩、穿越和重新展开，最小整队扫掠净空为 0.137 m。此结果覆盖已知静态柱体地图、受限场地、保守时标和每图一个固定起始扰动。 [三档地图与筛选规则](../26-12-08-net_forest_random/README.md) · [60 图复测](26-12-10-differential-verification/holdout/) · [桌面运行](26-12-10-differential-verification/desktop/summary.json) · [新图运行](26-12-10-differential-verification/new-map/summary.json)

```bash
base=quality_reports/26-12-08-net_forest_random
for level in low medium high; do
  python scripts/eval_net_forest_random.py "outputs/forest-differential-holdout/$level" \
    --airframe differential --difficulty "$level" --speed conservative \
    --map-file "$base/holdout/$level/maps.json"
done
python scripts/eval_net_forest_random.py outputs/forest-differential-new-map \
  --airframe differential --difficulty high --speed conservative --seed 26991000 --maps 1
```
