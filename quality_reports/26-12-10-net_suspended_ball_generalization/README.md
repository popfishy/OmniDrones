# DifferentialUAV 悬球承接的初始条件泛化

在 Isaac Sim 4.1.0 的静止悬球场景中，用每回合生成的五次样条参考、Lee 跟踪控制和 MAPPO 残差，检验同一个控制器能处理的球高和绳网起点范围。球高为 3.10–3.70 m，绳网整体前后位置为 −10.5 至 −8.0 m、左右为 −0.75 至 0.75 m、初始高度相对原构型偏移 −0.20 至 0.20 m。球的平面位置、悬点、40 g 质量、0.45 N 断绳阈值和原通过判据沿用固定场景。策略输入取自仿真。另设带球高偏差和绳网位置噪声的评估。

参考轨迹沿用基线样条，加上分段五次多项式的起点和球高修正，并按解析导数更新速度和加速度。四机共用同一回合参考。采样、悬绳的平衡静长计算、参考生成及奖励计数按环境独立重置。 [12 个开发场景及部分重置结果](validation/development/summary.json) · [固定场景回归](validation/historical/baseline/summary.json)

## 结果

按冻结规则选中了两组各一份权重，均来自种子 30102、507,904 环境帧的阶段检查点，随后对全部 60 个留出组合使用同一份权重。名义步长下，两组 MAPPO 和 Lee 零残差均为 60/60。8 ms 下，Lee 零残差、原奖励 MAPPO 和分阶段奖励 MAPPO 分别通过 56/60、57/60 和 58/60。分阶段奖励组在低、中、高球高档分别为 20/20、18/20、20/20。两次细步长失败都在接触后掉球，悬绳已断裂但未达到原断绳归因或持续承托判据。名义步长的分阶段奖励组接触前实测速度约 1.99–2.00 m/s。本次数据覆盖冻结的球高与起点范围，三组名义步长均全数通过，细步长样本不足以据此确认学习残差的优势。 [完整评估和回放](results.md) · [分阶段奖励冻结策略](frozen/staged.pt) · [原奖励冻结策略](frozen/legacy.pt)

开发场景 730111 的球高为 3.697 m，绳网起点约为 (−10.08, −0.70) m，整体初始高度偏移 −0.013 m。回放从重置录至实际成功终止。这个开发回合使用首个训练种子的全预算检查点。还用超出训练范围的 5.8 m 球高核对了触顶参考的拒绝及同批环境的隔离。 [3.697 m 球高开发回放](validation/preview/episode.mp4) · [参考拒绝和并行重置](validation/reference-rejection/episodes.csv)

## 训练与评估命令

在已配置 Isaac Sim 4.1.0 的 `sim` 环境下，从仓库根目录执行。训练使用 64 个并行环境，两种奖励各三个种子，分别运行中心半幅和全幅课程。每组每种子的预算为 50 万及 150 万环境帧，向上对齐到完整收集批次。选模使用 [开发清单](development.json)，最终评估使用独立的 [60 个留出组合](holdout.json)。主验收要求完整通过至少 54/60，且低、中、高球分别至少 17/20。

```bash
src=quality_reports/26-12-10-net_suspended_ball_generalization
out=outputs/suspended-ball-generalization
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/run_suspended_ball_generalization.py "$src" "$out" all
```

`train`、`select`、`holdout`、`replay` 和 `report` 可作为单独阶段复跑。冻结策略写入输出目录的 `frozen/legacy.pt` 和 `frozen/staged.pt`。如需运行一个指定条件，将下例 JSON 中的四个环境字段换为目标值。`start_z_offset_m` 是相对原初始化构型的整体高度偏移。读取策略时使用与其选模对应的奖励组，原奖励策略可以省略奖励开关。

```bash
cat > /tmp/net-suspended-custom.json <<'JSON'
[{"seed": 90001, "ball_height_m": 3.55, "start_x_m": -9.6,
  "start_y_m": 0.4, "start_z_offset_m": -0.1}]
JSON
python scripts/eval_net_suspended_ball.py "$out/custom" \
  --airframe differential --scenarios /tmp/net-suspended-custom.json \
  --checkpoint "$out/frozen/staged.pt" --override high_speed_reward.enabled=true \
  --video --playback-speed 1
```
