# 四机绳网多门穿越实验

使用 Isaac Sim 4.1.0（`4.1.14801.71533b68.gl`）、Conda `sim`（Python 3.10.20）和 RTX 4070 Ti。四架 Hummingbird 通过四根各 12 节的吊索携带一张 6 × 6 节点柔性网。原有 `NetGate` 单门任务仍用原配置及检查点，四环境单门回归已通过。 [单门回归](single_regression.log)

## 布局和判定

场地为 48 m × 30 m。每组柱门净宽 6 m，圆柱高 6 m、直径 0.5 m。门心沿路线依次为 `(-5, -2.5)`、`(6, 2.5)`、`(17, -2.5)` m，柱心为各门心的 y 坐标加减 3.25 m。相邻门沿 x 间距 11 m，横移 5 m。起始中心 `(-10, -2.5)` m。双门和三门终点分别为 `(9.5, 2.5)` m 及 `(20.5, -2.5)` m。初始最大横向占用 1.830 m，居中时两侧名义净空各 2.085 m。

每步为机体、吊索节和每条网边计算保守包络，载球时也加入球体包络。逐门判断相邻物理步之间的扫掠接触和开口边界。等所有组件过了当前门后缘才推进门序。整队还必须到达末门后的终点。碰柱优先于成功。保守包络可能把近距离掠过归为接触。验证脚本在 Isaac Sim 中对读取的组件包络构造逐门通过、越序、绕柱、越顶、网／吊索／球擦柱、步间擦柱和尾部未过等用例，带有预期及实际门编号。每种工况也进行了单环境和四环境的重复重置及实际短回合。 [双门回归](double/verification/4env.log) · [三门回归](triple/verification/4env.log) · [载球回归](triple_loaded/verification/4env.log)

载球使用半径 0.13 m、质量 0.04 kg 的球。球心固定在中央节点 `node_2_2` 的局部 +z 方向 0.15 m，球体的质量、质心和惯量合并入该节点，PhysX 实际读取的节点质量为 0.05 kg。球与节点没有相对自由度。短回合中，球与网边中心线的最大几何交叠约 6.9 mm，球底距地约 2.21 m 或更高。初测时载荷导致虚拟网边伸长超过原 0.40 m 限值，因此载球配置使用独立的虚拟边刚度 12 N/m、阻尼 0.45 N·s/m 和 1.0 N 限力。空网沿用原参数。 [载球初测](triple_loaded/verification/diagnostic.log)

## 训练与结果

三种工况各从随机初始化训练 65,536 帧，使用 16 个并行环境，种子分别为 57、58、59。前 32,768 帧使用固定起点，此后纵向扰动 ±0.25 m、横向扰动 ±0.9 m。MAPPO 为共享 actor、集中 critic。每机新增下一道门相对网中心的位置和完成门数。Lee 控制器跟踪编队参考，策略输出三轴速度残差。训练曲线记录了团队回报、整条路线通过率、逐门通过率和碰柱率。使用各自 20 个开发起点比较 32,768 与 65,536 帧检查点，先比较完整通过次数，再比较通过回合平均用步。最终用确定性动作评估磁盘重新加载的模型。

| 工况 | 选定帧数 | 完整通过 | 碰柱 | 其他未通过 | 逐门通过 | 平均物理步 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 双门空网 | 32,768 | 100/100 | 0 | 0 | 100、100 | 806.99 |
| 三门空网 | 65,536 | 100/100 | 0 | 0 | 100、100、100 | 1,241.66 |
| 三门载球 | 65,536 | 100/100 | 0 | 0 | 100、100、100 | 1,246.42 |

三组均达到 90/100 验收线。三门空网和三门载球在同一批 100 个起点上评估。对每种工况，在相同留出起点上另测两种零残差基线。固定直行基线在第二门失败，双门碰柱 18 次、三门空网和载球各碰柱 20 次，其余均绕过有效开口。带门间横向参考、零残差的基线在三组中均为 100/100，平均用步为 813.83、1,254.36 和 1,254.07。因此，这组固定布局中，训练后策略与带横向参考的零残差控制通过率相同，平均完成步数分别少 6.84、12.70 和 7.65 步。载球的网边参数也有调整，空网与载球数据同时包含载荷和网边参数的影响。

| 工况 | 冻结策略 | 逐回合结果 | 训练曲线 | 视频 |
| --- | --- | --- | --- | --- |
| 双门空网 | [检查点](double/evaluation/selected.pt) | [CSV](double/evaluation/holdout.csv) · [JSON](double/evaluation/holdout.json) | [曲线](double/training/curves.png) | [成功](double/evaluation/episode_52000.mp4) · [基线碰柱](double/straight-zero/episode_52000.mp4) |
| 三门空网 | [检查点](triple/evaluation/selected.pt) | [CSV](triple/evaluation/holdout.csv) · [JSON](triple/evaluation/holdout.json) | [曲线](triple/training/curves.png) | [成功](triple/evaluation/episode_54000.mp4) · [基线碰柱](triple/straight-zero/episode_54004.mp4) |
| 三门载球 | [检查点](triple_loaded/evaluation/selected.pt) | [CSV](triple_loaded/evaluation/holdout.csv) · [JSON](triple_loaded/evaluation/holdout.json) | [曲线](triple_loaded/training/curves.png) | [成功](triple_loaded/evaluation/episode_54000.mp4) · [基线碰柱](triple_loaded/straight-zero/episode_54004.mp4) |

各工况目录的 `zero/` 和 `straight-zero/` 包含两种基线的完整记录。冻结策略的留出回合均成功，失败视频来自固定直行基线。选定检查点和代表回放随实验报告归档。

## 复现

在仓库根目录运行。每次将 `task`、`run`、`seed`、`dev`、`hold`、`gates` 按下表设置。先执行双门，再执行三门。三门空网通过后执行载球。

| task | run | seed | dev | hold | gates |
| --- | --- | ---: | ---: | ---: | ---: |
| NetGateDouble | double | 57 | 51000 | 52000 | 2 |
| NetGateTriple | triple | 58 | 53000 | 54000 | 3 |
| NetGateTripleLoaded | triple_loaded | 59 | 55000 | 54000 | 3 |

```bash
conda activate sim
out="$PWD/quality_reports/net_gate_course-26-12-02/$run"
mkdir -p "$out/training"
python scripts/test/check_net_gate_course.py --task "$task" --envs 1
python scripts/test/check_net_gate_course.py --task "$task" --envs 4
(
  cd scripts
  WANDB_DIR="$out/training" python train.py task="$task" algo=mappo_net_gate \
    headless=true record_video=false wandb.mode=offline total_frames=65536 \
    eval_interval=-1 save_interval=32 console.train_interval=16 seed="$seed" \
    +eval_at_start=false hydra.run.dir="$out/training/hydra"
)
```

将 `wandb_run` 指向新运行目录 `offline-run-…`。选模时检查两份开发集 CSV，并把选中的 `checkpoint_*.pt` 复制到 `evaluation/selected.pt`。已有实验的选择保存在各工况的 `evaluation/selection.json`。

```bash
python scripts/report_net_gate_training.py "$wandb_run"/run-*.wandb "$out/training" --gates "$gates"
for frames in 32768 65536; do
  python scripts/eval_net_gate.py "$wandb_run/files/checkpoint_$frames.pt" "$out/development/$frames" \
    --task "$task" --suite development --first-seed "$dev" --episodes 20
done

python scripts/eval_net_gate.py "$out/evaluation/selected.pt" "$out/evaluation" \
  --task "$task" --first-seed "$hold"
for baseline in zero straight-zero; do
  python scripts/eval_net_gate.py "$baseline" "$out/$baseline" --task "$task" --first-seed "$hold" --batch 25
done
python scripts/eval_net_gate.py "$out/evaluation/selected.pt" "$out/evaluation" \
  --task "$task" --first-seed "$hold" --video-seed "$hold"
```

在已生成的逐回合 CSV 中选取实际失败的种子，使用同一评估命令的 `--video-seed` 重放。录像与数值评估分开启动，以给 RTX 留足显存。
