# 四机柔性绳网时标轨迹跟踪

Isaac Sim 4.1.0（`4.1.14801.71533b68.gl`），Conda `sim`。四架 Hummingbird 携带 6 × 6 柔性网，依次穿过位于 `x = −9 m`、`x = +9 m` 的圆柱门，净开口分别为 **1.60 m 和 3.60 m**。`NetGateTrajectory` 与 `NetGateTrajectoryLoaded` 共享航点、时标、门位和随机起点分布。载球配置在 `node_2_2` 固定安装 40 g、半径 0.13 m 的球，计入节点质量、偏置质心、惯量和整队扫掠。该配置从重置起承载球。

## 参考轨迹与控制

`cfg/task/NetGateTrajectory.yaml` 定义 0–34 s 的航点。参考由三次样条插值生成，起终点指定零速度，中间点固定位置和时刻，速度及加速度由同一曲线解析求导。轨迹包含起步、窄门前后、高位航段、宽门和终点。以 2 ms 间隔检查了航点间的曲线与割线偏差、位置范围和运动学峰值。最大割线偏差为 0.794 m，主要与起停的时标有关。峰值速度为 1.138 m/s，峰值加速度为 0.495 m/s²。分段连接处位置、速度和加速度的不连续量各小于 10⁻¹⁵（双精度）。 [航点、系数与诊断](holdout/empty/zero/trajectory.json)

编队宽度单独用五次平滑函数调度。0–4.5 s 从原始横向尺度收缩至 55%，10.2–14.5 s 恢复原宽。航向为 0 rad。Lee 控制器使用每架飞机的参考位置、速度、构型前馈加速度及载荷补偿，另外保留网中心的有界竖向反馈。MAPPO 每架飞机输出三轴归一化位置残差，先用 0.20 s 时间常数平滑，共同分量保留，每机差分量乘以 0.30，再叠加至参考指令。零残差沿同一时标运行，原导引使用 `NetGateLoading` 的原速度与队形导引函数，在同一门、同一物理载荷和同一通行判据下运行。

每帧记录环境局部坐标下 36 个网节点的等权几何中心。原始速度用全部节点的等权速度平均，载球节点速度按 `v_origin = v_COM − ω × offset` 转换至几何原点。实际加速度由 0.120 s 一阶指数低通后的速度向后差分，首个重置样本记 0。实测物理步长为 `1/62 ≈ 0.016129 s`，实际沿程速度阈值也使用上述低通速度。样本 CSV 保留未滤波的位置和速度。净空是整队组件相邻步扫掠包围盒在门柱纵向范围内与开口边缘之间的最小侧向距离，碰撞同时按圆柱几何校核。网面下垂为当前四角平均高度减去最低网节点高度。

## 验收与范围

第一轮开发中，水平网中心反馈激发横向摆动，导致在窄门处耗尽净空。禁用水平网中心反馈后，空网、载球各 16 个开发回合均无碰撞。空载启动最大绳端偏差约 0.122 m，载球约 0.153 m，均发生在仿真重置后的初始下垂阶段。最终判据涵盖按序过双门和全过程零碰撞。4–31 s 评估区间内，位置 RMSE ≤ 0.20 m、峰值误差 ≤ 0.40 m，速度 RMSE ≤ 0.20 m/s，滤波后的沿程速度 ≥ 0.45 m/s。全程机间距 ≥ 0.60 m，过门侧向净空 ≥ 0.025 m。绳端偏差在 4 s 前限制为 0.18 m，之后为 0.12 m。冻结后的 40 g 开发复测为 16/16。 [原反馈失败数据](development/empty_repeat/development_trace.csv) · [载球复测](development/loaded_criteria/development.json)

重复重置回归覆盖单环境、4 并行环境和部分重置，其余环境的回合时钟与顺序保持连续。离线测试覆盖航点通过、分段连续性、有限差分导数一致性、编队宽度及非法时间输入。 [空网单环境](regression/empty_1env.json) · [空网并行](regression/empty_4env.json) · [载球并行](regression/loaded_4env.json)

MAPPO 短跑采样并更新 1,024 帧，保存和重载策略后跑过完整路线。正式训练分别使用种子 821、822，各采集 76,800 帧。两个检查点候选在开发种子 81600–81611 上按完整通过数、位置 RMSE、速度 RMSE 的顺序排名。空网选第 19,200 帧，载球选第 76,800 帧。留出起点由此前未用于选模或调参的种子 86400–86499 生成，六组均使用同一批起点。 [短跑重载](smoke/reload/development.json) · [空网选模](selection/empty/selection.json) · [载球选模](selection/loaded/selection.json) · [空网训练曲线](training/empty/curves.png) · [载球训练曲线](training/loaded/curves.png)

## 600 个匹配留出回合

| 工况 | 方法 | 双门通过 | 完整验收 | 位置 RMSE 均值 / m | 速度 RMSE 均值 / (m/s) | 窄门最小净空 / m | 宽门最小净空 / m |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 空网 | 原导引 | 100/100 | 0/100 | 1.4473 | 0.10510 | 0.1725 | 0.9105 |
| 空网 | 时标 + 零残差 | 100/100 | 100/100 | 0.0873 | 0.01609 | 0.1741 | 0.9112 |
| 空网 | 时标 + MAPPO | 100/100 | 100/100 | 0.0880 | 0.01616 | 0.1717 | 0.9106 |
| 40 g | 原导引 | 100/100 | 0/100 | 1.4401 | 0.10594 | 0.1751 | 0.9179 |
| 40 g | 时标 + 零残差 | 100/100 | 100/100 | 0.0919 | 0.04185 | 0.1767 | 0.9145 |
| 40 g | 时标 + MAPPO | 100/100 | 100/100 | 0.0819 | 0.04184 | 0.1741 | 0.9125 |

六组均无碰柱。两组原导引的首个失败均为启动阶段机间距低于 0.60 m，其后的时标位置误差也超限。空网 MAPPO 的位置 RMSE 与零残差接近，载球 MAPPO 的均值低约 9.9 mm，窄门最小侧向净空低约 2.7 mm，通行率相同。 [汇总与冻结标准](comparison.json) · [空网原导引](holdout/empty/legacy-zero/holdout.csv) · [空网零残差](holdout/empty/zero/holdout.csv) · [空网 MAPPO](holdout/empty/mappo/holdout.csv) · [载球原导引](holdout/loaded/legacy-zero/holdout.csv) · [载球零残差](holdout/loaded/zero/holdout.csv) · [载球 MAPPO](holdout/loaded/mappo/holdout.csv)

40 g 球在本实验中随重置预装，`cargo_recovery_s` 为不适用。现有 `NetGateLoading` 采用独立时钟在约 15.85 s 释放独立小球。其另一组 100 个留出起点（76100–76199）中，零残差与 MAPPO 均完成载荷转移，平均恢复时间分别为 0.747 s 和 1.264 s。这一结果使用现有定时装载与柔性承载代理。当前代码下重新运行该任务的单环境定时装载回归，通过两门、释放、承载、保持和恢复检查。 [定时装载兼容回归](regression/net_gate_loading_compat/success_1env.json) · [定时装载既有数据与录像](../26-12-02-net_gate_loading/README.md) · [独立台架断绳与转移](../26-12-04-breakaway_rope/README.md)

## 回放与检查点

- 空网 MAPPO。 [录像](playback/empty/episode_86400.mp4) · [逐步数据](playback/empty/video_86400_trace.csv) · [位置、速度和加速度](playback/empty/video_86400_trace.png) · [误差曲线](playback/empty/video_86400_trace_error.png) · [检查点](selection/empty/selected.pt)
- 载球 MAPPO。 [录像](playback/loaded/episode_86400.mp4) · [逐步数据](playback/loaded/video_86400_trace.csv) · [位置、速度和加速度](playback/loaded/video_86400_trace.png) · [误差曲线](playback/loaded/video_86400_trace_error.png) · [检查点](selection/loaded/selected.pt)
- 原导引的首个失败可在回放的 1.69 s 处复核，录像标注机间距超限。 [录像](playback/legacy/episode_86400.mp4) · [逐步数据](playback/legacy/video_86400_trace.csv)

## 复现

使用仓库根目录。`OUT` 可指向一个新目录，默认命令示例使用绝对路径。选定检查点和代表回放随实验报告归档。

```bash
conda activate sim
OUT="$PWD/quality_reports/26-12-04-net_gate_trajectory"

python scripts/test/test_net_gate_trajectory.py
python scripts/test/check_net_gate_trajectory_reset.py "$OUT/regression/empty_1env.json" --envs 1
python scripts/test/check_net_gate_trajectory_reset.py "$OUT/regression/empty_4env.json" --envs 4
python scripts/test/check_net_gate_trajectory_reset.py "$OUT/regression/loaded_4env.json" --envs 4 --loaded

mkdir -p "$OUT/smoke"
(
  cd scripts
  WANDB_DIR="$OUT/smoke" python train.py task=NetGateTrajectory algo=mappo_net_gate \
    headless=true record_video=false wandb.mode=offline task.env.num_envs=4 \
    total_frames=1024 eval_interval=-1 save_interval=2 seed=81 +eval_at_start=false \
    "hydra.run.dir=$OUT/smoke/hydra"
)
SMOKE="$OUT/smoke/wandb/latest-run/files/checkpoint_final.pt"
python scripts/eval_net_gate.py "$SMOKE" "$OUT/smoke/reload" --task NetGateTrajectory \
  --suite development --episodes 1 --batch 1 --first-seed 81536

for condition in empty loaded; do
  case "$condition" in
    empty) task=NetGateTrajectory; seed=821 ;;
    loaded) task=NetGateTrajectoryLoaded; seed=822 ;;
  esac
  out="$OUT/training/$condition"
  mkdir -p "$out"
  (
    cd scripts
    WANDB_DIR="$out" python train.py "task=$task" algo=mappo_net_gate headless=true record_video=false \
      wandb.mode=offline task.env.num_envs=20 total_frames=76800 eval_interval=-1 save_interval=15 \
      "seed=$seed" +eval_at_start=false "hydra.run.dir=$out/hydra"
  )
  run="$out/wandb/latest-run"
  python scripts/report_net_gate_training.py "$(find -L "$run" -maxdepth 1 -name '*.wandb' -print -quit)" "$out" --gates 2
  for frames in 19200 76800; do
    python scripts/eval_net_gate.py "$run/files/checkpoint_$frames.pt" "$OUT/selection/$condition/$frames" \
      "--task=$task" --suite development --episodes 12 --batch 12 --first-seed 81600
  done
  case "$condition" in empty) chosen=19200 ;; loaded) chosen=76800 ;; esac
  # The documented choices reproduce the recorded runs. On a new run, rank
  # on development CSVs before running the holdout, as described above.
  cp "$run/files/checkpoint_$chosen.pt" "$OUT/selection/$condition/selected.pt"
  for method in legacy-zero zero mappo; do
    checkpoint="$method"
    if [[ "$method" == mappo ]]; then checkpoint="$OUT/selection/$condition/selected.pt"; fi
    python scripts/eval_net_gate.py "$checkpoint" "$OUT/holdout/$condition/$method" \
      "--task=$task" --suite holdout --episodes 100 --batch 25 --first-seed 86400
  done
  python scripts/eval_net_gate.py "$OUT/selection/$condition/selected.pt" "$OUT/playback/$condition" \
    "--task=$task" --suite holdout --episodes 1 --first-seed 86400 --video-seed 86400
done
python scripts/eval_net_gate.py legacy-zero "$OUT/playback/legacy" --task NetGateTrajectory \
  --suite holdout --episodes 1 --first-seed 86400 --video-seed 86400
python scripts/report_net_gate_trajectory.py "$OUT"
```
