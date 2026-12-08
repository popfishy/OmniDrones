# 四机绳网宽门—窄门—宽门实验

使用 Conda `sim`、Python 3.10.20 和 Isaac Sim 4.1.0（`4.1.14801.71533b68.gl`）。任务复用四架 Hummingbird、四根各 12 节的吊索、6 × 6 节点柔性绳网及三门载球的复合质量模型。球半径 0.13 m、质量 0.04 kg，固定于 `node_2_2` 局部 +z 方向 0.15 m，载球使用上一版已验证的虚拟网边参数。空网和载球共用同一道路线。

## 门尺寸与实测依据

| 道门 | 门心 (x, y) m | 净宽 m | 到下一门的 x 距离 m |
| --- | --- | ---: | ---: |
| 1 | (−9, −1) | 3.60 | 13 |
| 2 | (4, 1) | 1.60 | 13 |
| 3 | (17, −1) | 3.60 | — |

重置以 `x=-14.5 m` 为起点，以 `x=20.5 m` 为终点。固定柱直径 0.5 m、高 6 m，放在门心横向加减（净宽一半加 0.25 m）的位置。先把中间门设为 3.60 m，在每种工况用 4 个环境各重置 2 次，记录物理回合的包络，再使用 1.60 m 做同样开发复测。测量使用机体球形包络、各吊索节、网边和可选载荷的包络并集。

| 工况 | 第一门附近宽度 m | 第二门附近宽度 m | 第三门附近宽度 m | 纵向长度 m | 垂向占用 m |
| --- | --- | --- | --- | --- | --- |
| 空网 | 1.787–1.795 | 1.248–1.251 | 1.779–1.780 | 1.766–1.802 | 2.103–2.197 |
| 载球 | 1.775–1.781 | 1.241–1.244 | 1.764–1.766 | 1.760–1.798 | 2.152–2.257 |

门附近指网中心离对应门心不超过 0.8 m。两种工况此范围内的最小机间距分别约 0.666 m、0.653 m。最大绳端偏差约 0.061 m、0.066 m，最大虚拟网边伸长约 0.075 m、0.064 m。1.60 m 介于两种工况共同的展开与收缩宽度之间，开发试跑窄门实际侧向净空分别至少 0.166 m 和 0.171 m。宽门 3.60 m 为横向对准和重新展开留有余量。

在开发采样中，从上一门后 2.5 m 至达到下一个形态阈值，收缩约需 1.94–2.00 s、2.17–2.25 m，重新展开约需 2.52–2.71 s、2.82–3.03 m。两段门心距离都是 13 m，扣除约 1.81 m 的实测纵向占用及前后合计 0.50 m 的柱体半径后，约有 10.69 m 的平移区间。实际指令使用 3.6 m 平滑变形段，并以参考中心通过前一门后 2 m 为起点。逐门判定另外要求实际队形在进入柱体 x 向范围前持续满足要求至少 12 步（约 0.19 s），在整个扫掠通过期间维持目标形状与不少于 0.025 m 的侧向净空。展开要求两个横向相邻机对三维距离均至少 1.14 m、整体宽度至少 1.70 m，收缩要求分别不超过 0.87 m 与 1.52 m。

原始 [宽门空网采样](measurements/empty.csv)、[宽门载球采样](measurements/loaded.csv)、[窄门空网采样](measurements/empty_narrow.csv)、[窄门载球采样](measurements/loaded_narrow.csv) 按 4 个物理步记录一次尺寸、配对距离、最小机间距、绳端偏差和网边伸长。单环境和四环境均有重复重置与短回合记录。受控几何用例验证了展开碰窄门、收缩通过、第三门重新展开、过门但未重新展开、网或球在相邻步间擦柱。包络由仿真组件构造，受控几何用例使用合成位姿。扫掠使用保守包络，贴边时可能提前判碰。 [空网回归](checks/empty_4.log) · [载球回归](checks/loaded_4.log) · [原单门回归](checks/single_regression.log)

## 训练与独立评估

Lee 控制器跟踪前进及门间横向参考，并执行队形参考。该参考在窄门前收缩、窄门后恢复展开。每架机的 MAPPO 动作为三轴速度修正及一个宽度修正，四机的宽度修正取平均，再作用于横向队形参考。共享观测包括当前与下一门的相对位置和净宽、包络尺寸与机间距。团队奖励沿用路线任务，并为终局路线和形态同时达标增加奖励。

每种工况各训练 65,536 帧。种子分别为 81、82，使用 16 个并行环境。前 32,768 帧中门宽 1.75 m，后半阶段从上一阶段检查点恢复，在 1.60 m 中门训练并保留起点扰动。两种工况各从随机参数开始。使用开发集种子 71100–71119 比较 49,152 和 65,536 帧检查点，先比较完整成功次数，再比较平均步数，两者都选中 49,152 帧。最后在相同的种子 72100–72199 与对应起点上评估冻结策略和三类零残差对照。

| 工况 | 方法 | 路线通过 | 路线与队形均达标 | 窄门最小侧向净空 m | 成功路线平均步数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 空网 | MAPPO | 100/100 | 100/100 | 0.165 | 1,952.10 |
| 空网 | 固定展开 | 0/100 | 0/100 | −0.100 | — |
| 空网 | 固定收缩 | 100/100 | 0/100 | 0.165 | 1,964.21 |
| 空网 | 预设变形 | 100/100 | 100/100 | 0.166 | 1,964.20 |
| 载球 | MAPPO | 100/100 | 100/100 | 0.163 | 1,946.43 |
| 载球 | 固定展开 | 0/100 | 0/100 | −0.094 | — |
| 载球 | 固定收缩 | 100/100 | 0/100 | 0.171 | 1,964.54 |
| 载球 | 预设变形 | 100/100 | 100/100 | 0.170 | 1,964.07 |

固定展开的失败均为第二门碰柱。固定收缩均通过三道门，但第一、第三门未达到展开要求。预设变形对照与 MAPPO 的完整成功率相同，训练策略平均分别节省 12.10 步和 17.64 步，约 0.20 s 和 0.28 s。实验证据只覆盖当前固定布局与起点扰动，学习策略独立发现变形时序以及对新门位、门宽的泛化尚未验证。 [对照汇总](comparison.json)

| 工况 | 检查点 | 逐回合数据 | 训练曲线 | 回放 |
| --- | --- | --- | --- | --- |
| 空网 | [49,152 帧](empty/evaluation/selected.pt) | [留出](empty/evaluation/holdout.csv) | [宽门预训](empty/warmup/curves.png) · [最终窄门](empty/final/curves.png) | [成功](empty/evaluation/episode_72100.mp4) · [展开碰柱](empty/expanded/episode_72100.mp4) · [未重新展开](empty/compressed/episode_72100.mp4) |
| 载球 | [49,152 帧](loaded/evaluation/selected.pt) | [留出](loaded/evaluation/holdout.csv) | [宽门预训](loaded/warmup/curves.png) · [最终窄门](loaded/final/curves.png) | [成功](loaded/evaluation/episode_72100.mp4) · [展开碰柱](loaded/expanded/episode_72100.mp4) · [未重新展开](loaded/compressed/episode_72100.mp4) |

## 复现

在仓库根目录设置 `task=NetGateFormation; kind=empty; seed=81`，载球则设置 `task=NetGateFormationLoaded; kind=loaded; seed=82`。选定检查点、代表回放及训练曲线随实验报告归档。

```bash
conda activate sim
base="$PWD/quality_reports/net_gate_formation-26-12-02"
python scripts/measure_net_gate_formation.py "$base/measurements/${kind}_narrow.csv" \
  --task "$task" --width 1.60 --runs 2
python scripts/test/check_net_gate_formation.py --task "$task" --envs 1
python scripts/test/check_net_gate_formation.py --task "$task" --envs 4

for phase in warmup final; do
  dst="$base/$kind/$phase"
  mkdir -p "$dst"
  frames=32768
  width=1.75
  resume=()
  if [ "$phase" = final ]; then
    frames=65536
    width=1.60
    resume=("resume=$(find "$base/$kind/warmup" -name checkpoint_32768.pt -print -quit)")
  fi
  (
    cd scripts
    WANDB_DIR="$dst" python train.py "task=$task" algo=mappo_net_gate headless=true \
      record_video=false wandb.mode=offline "task.gate_widths=[3.6,$width,3.6]" \
      "total_frames=$frames" eval_interval=-1 save_interval=16 console.train_interval=16 \
      "seed=$seed" +eval_at_start=false "hydra.run.dir=$dst/hydra" "${resume[@]}"
  )
  python scripts/report_net_gate_training.py "$(find "$dst" -name 'run-*.wandb' -print -quit)" "$dst" --gates 3
done

for frames in 49152 65536; do
  ckpt=$(find "$base/$kind/final" -name "checkpoint_$frames.pt" -print -quit)
  python scripts/eval_net_gate.py "$ckpt" "$base/$kind/development/$frames" \
    --task "$task" --suite development --first-seed 71100 --episodes 20
done

out="$base/$kind/evaluation"
python scripts/eval_net_gate.py "$out/selected.pt" "$out" --task "$task" --first-seed 72100 --batch 25
for mode in expanded compressed adaptive; do
  python scripts/eval_net_gate.py zero "$base/$kind/$mode" \
    --task "$task" --formation-mode "$mode" --first-seed 72100 --batch 25
done
python scripts/eval_net_gate.py "$out/selected.pt" "$out" --task "$task" --first-seed 72100 --video-seed 72100
```

重训后，将开发集选中的候选检查点另存为 `evaluation/selected.pt` 再执行留出评估。失败回放可对对应的零残差模式加 `--video-seed 72100`。
