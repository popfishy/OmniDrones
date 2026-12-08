# NetGateLoading 固定悬绳装载实验

使用 Isaac Sim 4.1.0（`4.1.14801.71533b68.gl`）和 Conda `sim`。四架 Hummingbird 按预设航段携柔性绳网，通过净宽 1.60 m 的窄门，在静止装载站下方继续前进，承接定时释放的 40 g 球，再通过净宽 3.60 m 的宽门。原三门实验仍有独立配置与结果。

## 场景、接触与验收

窄门、装载点和宽门分别位于 `x=-9 m`、`x=-1 m` 和 `x=9 m`，横坐标方向的站间距为 8 m 和 10 m，终点为 `x=12 m`。确定性开发回合在网中心 `x=-7.89 m`、`z=2.56 m` 时完全退出窄门。网在退出后开始升高，释放时网中心约为 `(-1.05, 0, 3.05) m`，球心为 `(-1, 0, 3.22) m`。实际释放点至宽门有约 10 m，开发回合确认承载后约 0.31 s 达到恢复判据。留出评估中训练策略的最慢恢复约 1.53 s，仍在宽门之前。 [参考轨迹](verification/success_1env_trace.csv)

球是半径 0.13 m 的独立动态刚体，全程受重力。固定悬点使用只受拉的弹簧阻尼约束，初始张力等于球重。装载站依独立时钟，在 983 个物理步后关闭悬绳力，约为 15.855 s。没有使用实际断裂阈值。释放瞬间读取的位姿、线速度和角速度最大差值为 0。每次重置恢复球初始状态、时钟和悬绳力。

球与中央 4 × 4 网节点使用双向接触代理。承载面是随节点平均位置运动的有界圆盆近似，采用单向弹簧阻尼和限制切向摩擦，并将反力分配给实际仿真节点。代理可产生反弹、滚动和掉落，不对球施加吸附约束。测试中的合力平衡误差最大约 2.38×10⁻⁷ N，参考回合最后 300 步平均支撑力为 0.39261 N，40 g 球的理论重量为 0.39240 N。代理最大压入量在选定策略的留出回合中约 49 mm，因此数据适用于该近似模型的流程验证。 [单环境测试](verification/success_1env.json) · [四环境测试](verification/success_4env.json)

装载航段最低前进速度设为 0.50 m/s，以实际网节点的平均沿程速度判定。参考回合释放后的检查窗口内最低约 0.79 m/s。球须连续受支撑约 0.24 s 才计入装载。恢复判据同时检查支撑、球相对网面的速度和绳端偏差，连续约 0.32 s 后登记恢复。终点检查球仍在承载区内且最近 3 个物理步有支撑。整队及释放后的球参与逐组件扫掠，碰撞优先。回归覆盖重复重置、悬挂、释放连续性、落空、装载后受到外加扰动而掉落、过早释放和只有球扫到宽门柱体。

## 训练与独立评估

预设参考与 Lee 控制器负责沿固定装载航段前进、爬升及横向编队变化。MAPPO 输出三轴速度残差，用于前进和稳定控制，释放时钟与策略分离。正式训练使用 16 个并行环境、种子 94，总计 65,536 帧。前 16,384 帧使用固定起点，之后加入纵向 ±0.10 m 和横向 ±0.12 m 的起点扰动。初版开发检查暴露出局部节点振动导致的误终止，复核后改用承载区整体相对速度，并在终点检查当前位置和近期支撑。训练日志和曲线保留了该开发过程，独立评估以最终判据为准。候选检查点在种子 75400–75415 的开发集均为 16/16，选定平均用步最短的 16,384 帧检查点。

| 同一组 100 个留出起点 | 空网过窄门 | 完成装载 | 保持载荷 | 恢复稳定 | 载球过宽门及完整成功 | 平均恢复时间 | 宽门最小侧向净空 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 冻结 MAPPO | 100 | 100 | 100 | 100 | **100** | 1.264 s | 0.912 m |
| 零残差参考 | 100 | 100 | 100 | 100 | **100** | 0.747 s | 0.912 m |

两组使用相同的 76100–76199 留出种子，无碰柱或失败回合。相对零残差参考，MAPPO 未提高成功率，平均恢复反而约慢 0.52 s。回放中的失败来自注入了偏移或扰动的回归实验。

- [选定检查点](evaluation/selected.pt) · [逐回合结果](evaluation/holdout.csv) · [零残差逐回合结果](zero/holdout.csv) · [选模记录](evaluation/selection.json)
- [训练曲线](final_training/curves.png) · [训练指标](final_training/metrics.csv) · [训练日志](final_training/train.log)
- [成功回放](evaluation/episode_76100.mp4) · [落空回放](verification/missed.mp4) · [掉落回放](verification/dropped.mp4)

## 复现命令

在仓库根目录运行。选定检查点和代表回放随实验报告归档。

```bash
conda activate sim
out="$PWD/quality_reports/net_gate_loading-26-12-02"
for pair in success:1 success:4 missed:1 dropped:1 early:1 ball_gate:1; do
  IFS=: read -r test_case workers <<< "$pair"
  python scripts/test/check_net_gate_loading.py "$out/verification" --case "$test_case" --envs "$workers"
done

mkdir -p "$out/final_training"
(
  cd scripts
  WANDB_DIR="$out/final_training" python train.py task=NetGateLoading algo=mappo_net_gate \
    headless=true record_video=false wandb.mode=offline task.centered_frames=16384 \
    total_frames=65536 eval_interval=-1 save_interval=16 seed=94 +eval_at_start=false \
    "hydra.run.dir=$out/final_training/hydra"
)

# Evaluate candidate checkpoints on the development starts before copying the selected one.
python scripts/eval_net_gate.py CHECKPOINT "$out/dev_candidate" --task NetGateLoading \
  --suite development --first-seed 75400 --episodes 16 --batch 16
python scripts/eval_net_gate.py "$out/evaluation/selected.pt" "$out/evaluation" \
  --task NetGateLoading --first-seed 76100 --batch 25
python scripts/eval_net_gate.py zero "$out/zero" --task NetGateLoading --first-seed 76100 --batch 25
python scripts/eval_net_gate.py "$out/evaluation/selected.pt" "$out/evaluation" \
  --task NetGateLoading --first-seed 76100 --video-seed 76100
```
