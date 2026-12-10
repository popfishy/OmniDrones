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

原生 1920 × 1080，按约 0.8 倍速播放，轨迹小图在左下。成功回合录至实际终止。两段高难自适应另录 8 秒仿真悬停。固定展开对照片录到碰撞终止。自研机结果覆盖这三张代表地图，既有 60 张留出地图的统计对应 Hummingbird。

```bash
conda activate sim
root=quality_reports/26-12-08-net_forest_random_rotors/reproduction
maps=quality_reports/26-12-08-net_forest_random/development
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/eval_net_forest_random.py \
  "$root/differential-high" --airframe differential --difficulty high --speed conservative \
  --map-file "$maps/high/maps.json" --video --video-success-tail 8
```
