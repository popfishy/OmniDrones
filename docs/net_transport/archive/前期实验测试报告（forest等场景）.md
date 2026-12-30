# 四机柔性绳网系统协同穿越实验总结与论文路线

复现实验可直接跳到[训练、测试与回放复现](#训练测试与回放复现)。

## 研究对象与范围

本项目源于开题报告第二项研究内容，研究四架多旋翼无人机通过吊索协同携带柔性绳网、按顺序穿越柱形障碍物的轨迹规划与控制问题。开题报告用于说明研究背景，当前研究方法与结论以已实现任务及其数据为依据。早期工作包含 OmniDrones 示例复现、`DifferentialUAV` 模型调试和 `NetCaptureCloth` 场景搭建。门道、悬球及柱林留出集的定量结果来自 Isaac Sim 4.1.0 中的四架 Hummingbird、四根分节吊索与一张 6 × 6 节点柔性绳网。`DifferentialUAV` 已在三张代表性二维柱林地图上完成验证。 [技术笔记](NetCapture技术笔记.md) · [双机型实验](../quality_reports/26-12-08-net_forest_random_rotors/README.md)

早期仿真先后遇到场景可运行但无法启动训练、并行环境重置后绳网错位等问题。后续门道任务复用关节树和有限幅值的弹簧阻尼连接，在重置后核查机体、吊索节和网节点位姿，并分别检查单环境、并行环境和局部重置。过门判定覆盖机体、吊索和网格边的逐步扫掠包络，载球时纳入球体包络。通过当前门以后才推进门序，整队越过末门并到达终点才计入路线通过。 [静态场景与扫掠验证](../quality_reports/session_logs/2026-12-02_static-gate.md)

## 任务需求与实验结果

| 阶段 | 任务需求 | 已验证结果 |
| --- | --- | --- |
| 单门协同穿越 | 从最简单的空网场景开始。训练四机策略，使机体、吊索和柔性网整体穿过两根圆柱之间的通道，飞行中无碰撞，整队通过后到达终点。检查重复重置后是否仍可执行。 | 6 m 净宽单门，冻结 MAPPO 在 100 个留出起点上完整通过 100/100。居中初始最大横向尺寸约 1.83 m。 [恢复早期报告与回放](../quality_reports/README.md#早期结果恢复) |
| 双门、三门与预置载荷 | 将一组圆柱扩展至两组、三组，使用横向错列门位要求编队转向并按序穿越。先完成空网，再从重置起携带 40 g 球，复用三门路线验证载荷条件。 | 双门空网、三门空网、三门载球的冻结 MAPPO 均为 100/100。带门间横向参考的零残差基线也均为 100/100，固定直行基线均在第二门失败。载球配置另调整了虚拟网边参数。 |
| 三门异宽穿越 | 根据整队横向、纵向尺寸以及变形所需距离确定门宽和门间距。第一门允许展开，第二门要求提前收缩，第三门要求重新展开。空网和预置载荷均需同时满足过门和队形要求。 | 三门净宽为 3.60、1.60、3.60 m，相邻门心纵向距离 13 m。展开横向尺寸约 1.76–1.80 m，收缩后约 1.24–1.25 m。冻结 MAPPO 与预设变队形方法均为 100/100。固定展开在窄门碰柱，固定收缩通过三门但未完成规定的展开。 |
| 飞行途中承接惰性球 | 目标流程为空网通过窄门，在持续前进时承接高于初始飞行高度的 40 g 惰性球，载荷转移后保持队形和载荷稳定，最后通过宽门。拟研究前后排差动升降所形成的网面俯仰，以及网与球相互作用能否引发悬挂解除。 | `NetGateLoading` 完成了定时释放条件下的承接与运输。零残差和冻结 MAPPO 均为 100/100，平均恢复时间为 0.747 s 和 1.264 s。约 15.85 s 的释放由独立时钟触发，接触代理向网节点分配承托反力。该数据对应定时释放工况。 [定时装载实验](../quality_reports/26-12-02-net_gate_loading/README.md) · [回放](../quality_reports/26-12-02-net_gate_loading/evaluation/episode_76100.mp4) |
| 载荷接触与悬挂解除的分项验证 | 单独核查球体由受悬挂约束到恢复重力主导运动时的状态连续性，并测量支撑反力、反弹及滚落。用固定试件和独立台架判断物理模型能否复现各过程。 | 固定试件记录了自由落体、承托、反弹和滚落。独立悬绳台架五种工况各重复三次，共 15/15。静态悬绳张力约 0.3924 N，约 0.4407 N 时保持，计算张力约 0.45015 N 时解除，解除瞬间位姿及速度连续。 [恢复固定试件数据](../quality_reports/README.md#早期结果恢复) · [悬绳台架](../quality_reports/26-12-04-breakaway_rope/README.md) |
| 双门时标轨迹跟踪 | 将柔性网几何中心作为平移状态的代表。以关键时刻的三维位置、速度和加速度构造连续时间参考，比较原导引、带时标参考的零残差控制和冻结 MAPPO。空网和预置球使用同一参考。 | 基础参考时长 34 s，参考峰值速度 1.138 m/s。600 个匹配回合均通过两门，原导引在两种工况下均为 0/100 完整达标，首项为启动阶段机间距。时标零残差和冻结 MAPPO 在两种工况下均为 100/100。载球平均位置 RMSE 分别为 0.0919 m、0.0819 m。 [轨迹、评估与回放](../quality_reports/26-12-04-net_gate_trajectory/README.md) |
| 飞行中承接悬挂惰性球 | 在无柱室内场景中，网与悬挂的 40 g 球接触，使悬绳张力超过 0.45 N。核验断裂归因、持续承托、载球运输和终点恢复。 | Hummingbird 使用 Lee 零残差。参考竖直速度为 1.40 m/s 时，独立俯仰和滚转组完整通过 20/20，等高组为 18/20。静止悬挂和无接触飞越均未触发断裂。 [逐回合判据与回放](../quality_reports/26-12-07-net_suspended_ball/README.md) |
| 自研机悬球承接边界 | 将机型替换为 `DifferentialUAV`，分别提高接触总速度、航迹仰角和实测网面倾角，并复测相邻失效档。 | 最快可靠档实测总速度 2.912–2.923 m/s，20/20。组合 27° 俯仰指令组的实测网面倾角均值为 32.58°，名义步长 18/20，代表回合在 8 ms 步长掉球。 [边界实验、数据和回放](../quality_reports/26-12-09-net_suspended_ball_differential/README.md) |
| 预置载球的柱林穿越 | 从分行柱林扩展到二维随机布局，检验固定展开不可贯通、收缩可通过和通过后再次展开。用同一地图比较保守与快速时标。 | 二维柱林低、中、高各 20 张留出地图，两种时标合计完整通过 120/120，高难快速平均前进速度为 1.658 m/s。`DifferentialUAV` 在三张原代表地图上以保守时标完整通过。 [旧分行柱林](../quality_reports/26-12-07-net_forest/README.md) · [二维随机柱林](../quality_reports/26-12-08-net_forest_random/README.md) · [双机型回放](../quality_reports/26-12-08-net_forest_random_rotors/README.md) |
| 自研机载球柱林提速 | 在原低、中、高代表图的林区内实现 5 m/s 高速穿越，同时满足载荷、队形、扫掠净空和原全程判据。 | **林区内 5 m/s 未达标，0/3。** 原场地首轮九次提速试验均未完整通过。加长缓冲区的通过回合中，低、中、高难的林内峰值分别为 2.54、1.41、2.08 m/s。 [验收口径与原场地复现](#柱林提速验收更正) |
| 自研机悬球高速承接 | 逐档提高首次接触前一步的网心三维速度，度量触球、悬绳断裂归因、持续承托与终点恢复。用匹配起点和 8 ms 物理步长复查相邻工况。 | 名义步长的最快可靠档在 4.475–4.491 m/s 完整通过 20/20。更高速档在 5.210–5.249 m/s 均触球，完整通过 0/20，首项均为接触前绳端偏差。 [试验报告与回放](../quality_reports/26-12-09-net_suspended_ball_speed/README.md) |

## 三维机动与高竖直速度跟踪

三维机动的任务要求是在窄门与宽门之间增加运动复杂度，依次考察沿程变速、高度变化、转向与倾转，在机动结束后恢复稳定队形再进宽门。生成器分别定义空间路径、速度分配、队形宽度和姿态，位置、速度与加速度来自同一时标参考。窄门和宽门净宽分别为 1.60 m、3.60 m，高难轨迹按机动长度与恢复距离调整门位。下表数值为代表性空网回合的三维速度峰值。 [轨迹课程与冻结判据](../quality_reports/26-12-04-net_gate_maneuvers/README.md)

| 难度 | 具体机动要求 | 实测三维速度峰值 | 回放 |
| --- | --- | ---: | --- |
| L1 | 分段加速、减速并再次加速，与波峰或波谷的升降段同步 | 1.94–1.96 m/s | [波峰](../quality_reports/26-12-04-net_gate_maneuvers/video/empty/crest/zero/episode_95100.mp4) · [波谷](../quality_reports/26-12-04-net_gate_maneuvers/video/empty/valley/zero/episode_95100.mp4) |
| L2 | 跟踪左右起始方向各异的三维 S 形轨迹，在反向转弯时保持机间距与门前恢复能力 | 2.52–2.82 m/s | [左起](../quality_reports/26-12-04-net_gate_maneuvers/video/empty/s_left/zero/episode_95100.mp4) · [右起](../quality_reports/26-12-04-net_gate_maneuvers/video/empty/s_right/zero/episode_95100.mp4) |
| L3 | 完成连续反向转弯，或在爬升后下降并拉平，通过宽门前完成恢复判定 | 3.24–3.35 m/s | [连续反向转弯](../quality_reports/26-12-04-net_gate_maneuvers/video/empty/reversals/zero/episode_95100.mp4) · [下降拉平](../quality_reports/26-12-04-net_gate_maneuvers/video/empty/dive_recovery/zero/episode_95100.mp4) |
| L4 | 完成带滚转的爬升螺旋和空间八字，验证倾转方向与连续姿态响应 | 3.22–3.33 m/s | [爬升螺旋](../quality_reports/26-12-04-net_gate_maneuvers/video/empty/helix/zero/episode_95100.mp4) · [空间八字](../quality_reports/26-12-04-net_gate_maneuvers/video/empty/figure_eight/zero/episode_95100.mp4) |

空网八条标准轨迹在零残差、旧 MAPPO 和本课程 MAPPO 下均达到 18/20 验收线。载球标准螺旋三种方法均为 20/20。载球标准连续反向转弯和标准八字均为 0/20 完整达标，首项失败指标均为绳端偏差。在保持八字空间路径、降低速度并减小滚转后，零残差达到 20/20，代表回合实测峰值速度为 2.63–2.67 m/s。高倾角空网压力试验的网面倾角约 51°，随后绳端偏差增长并终止。载球左起 S 弯的零残差、旧 MAPPO 和本课程 MAPPO 分别为 20/20、17/20、5/20，差异主要来自宽门前恢复判定。 [留出汇总](../quality_reports/26-12-04-net_gate_maneuvers/comparison.json) · [八字载球回放](../quality_reports/26-12-04-net_gate_maneuvers/video/loaded/figure_eight_gentle/zero/episode_95100.mp4) · [高倾角空网回放](../quality_reports/26-12-04-net_gate_maneuvers/video/empty/figure_eight_stress/zero/episode_95100.mp4)

高竖直速度实验进一步要求机动过程中保持向前运动，显式指定网心位置、速度和加速度参考，并独立指定编队俯仰、滚转和间距。俯仰参考产生前后排高度差，滚转参考产生左右排高度差。各机跟踪指令包含编队偏移的一阶与二阶导数。评价同时记录网心航迹倾角、实际网面姿态、机体高度差、投影面积、网面下垂和绳端偏差。 [高竖直速度实验详表、回放与复现](四机绳网高竖直速度轨迹实验.md)

| 分组 | 验证要求 | 实测峰值竖直速度（爬升 / 下降） | 空网 / 40 g 完整通过 |
| --- | --- | ---: | ---: |
| A15 | 持续陡爬、前后排错高，下降恢复入门高度。以同轨迹等高编队测量姿态响应与滞后 | +1.57 / −1.37 m/s | 20/20 / 20/20 |
| B16 | 连续完成爬升、竖直速度反向、下降和拉平，分别验收爬升和下降时窗 | +1.67 至 +1.68 / −1.35 至 −1.34 m/s | 20/20 / 20/20 |
| C20_short | 在横向转弯中叠加陡爬和双轴姿态变化，收势后过宽门。实测速度连续超过参考爬升目标的 80% 约 1.23 s | +2.04 / −1.65 m/s | 20/20 / 20/20 |

C20_short 载球组的前后排与左右排峰值高度差约 0.186 m 和 0.227 m，网面峰值俯仰与正滚转约 11.6° 和 14.0°，最大下垂约 0.419 m。组合机动的冻结判据分别检查各时窗。额外要求高速爬升、两轴网面姿态和两组高度差同时达标时，代表回合的连续时长为空网约 0.23 s、载球 0 s，载球高速段前后排高度差偏小。等高对照显示队形高度分配改变了网面姿态，所测峰值下垂和最小投影面积变化很小。冻结 MAPPO 与零残差在短平台的通过数均为 20/20，恢复时间均约 0.236 s。 [逐回合对照](../quality_reports/26-12-04-net_gate_vertical/comparison.json) · [代表回合时窗](../quality_reports/26-12-04-net_gate_vertical/trace_metrics.json)

## 训练、测试与回放复现

在已配置 Isaac Sim 4.1.0 的 Bash 终端内执行。先运行一次公共设置，再选择对应任务的代码块。`ARCHIVE` 提供已提交的冻结检查点和地图。`REPRO` 是一份新建的输出目录，可以在同一 Bash 会话内用于各任务。`zero` 表示 Lee 底层控制继续跟踪参考，策略残差为零。复查历史结果时直接运行读取 `ARCHIVE` 检查点的代码块。重训后先按开发集的完整通过次数和成功回合平均用步选模，再把评估命令中的 `ckpt` 改为选中的新检查点并跑留出集。 [环境安装与故障排查](NetCapture技术笔记.md) · [实验输出索引](../quality_reports/README.md)

门道测试生成 `holdout.csv` 和 `holdout.json`，悬球、柱林评估生成 `episodes.csv` 和 `summary.json`。柱林瓶颈数据见 `bottlenecks.csv`，录像时同时保存参考和实测轨迹。`--first-seed` 与 `--seed` 在评估入口中分别控制对应任务的起点或地图，按任务代码块中的用途填写。

```bash
conda activate sim
cd "$(git rev-parse --show-toplevel)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ARCHIVE="$PWD/quality_reports"
mkdir -p "$PWD/outputs"
REPRO=$(mktemp -d "$PWD/outputs/net-repro-XXXXXX")
printf 'Reproduction outputs: %s\n' "$REPRO"

train_net() {
  local task=$1 dst=$2 frames=$3 seed=$4 interval=$5
  shift 5
  mkdir -p "$dst"
  (
    cd scripts || exit
    WANDB_DIR="$dst" python train.py "task=$task" algo=mappo_net_gate \
      headless=true record_video=false wandb.mode=offline "total_frames=$frames" \
      "seed=$seed" "save_interval=$interval" "hydra.run.dir=$dst/hydra" "$@"
  )
}
```

### 单门、双门与三门

单门默认 16 环境，从种子 37 训练 98,304 帧。双门和两种三门工况各训练 65,536 帧，候选检查点为 32,768 和 65,536 帧。下表给出重训时的选模和留出种子。单门、多门和三门异宽的冻结权重已移出工作区，复测前请先按[早期结果恢复](../quality_reports/README.md#早期结果恢复)提取到 `$early`。

| 任务 | 训练种子 | 开发集起始种子 | 留出集起始种子 |
| --- | ---: | ---: | ---: |
| `NetGate` | 37 | 31000 | 41000 |
| `NetGateDouble` | 57 | 51000 | 52000 |
| `NetGateTriple` | 58 | 53000 | 54000 |
| `NetGateTripleLoaded` | 59 | 55000 | 54000 |

```bash
# 重置测试与训练
python scripts/test/check_net_gate.py --envs 1 --resets 100
python scripts/test/check_net_gate.py --envs 4 --resets 20
train_net NetGate "$REPRO/single/train" 98304 37 16 eval_interval=16 console.train_interval=8
for spec in 'NetGateDouble double 57 51000' 'NetGateTriple triple 58 53000' \
            'NetGateTripleLoaded triple_loaded 59 55000'; do
  read -r task variant seed dev <<< "$spec"
  python scripts/test/check_net_gate_course.py --task "$task" --envs 4
  train_net "$task" "$REPRO/course/$variant/train" 65536 "$seed" 32 \
    eval_interval=-1 +eval_at_start=false console.train_interval=16
  for frames in 32768 65536; do
    python scripts/eval_net_gate.py \
      "$REPRO/course/$variant/train/wandb/latest-run/files/checkpoint_$frames.pt" \
      "$REPRO/course/$variant/development/$frames" --task "$task" \
      --suite development --first-seed "$dev" --episodes 20
  done
done
for frames in 32768 65536 98304; do
  python scripts/eval_net_gate.py "$REPRO/single/train/wandb/latest-run/files/checkpoint_$frames.pt" \
    "$REPRO/single/development/$frames" --task NetGate --suite development --first-seed 31000 --episodes 20
done
```

```bash
# 用冻结权重复测与录像
ckpt="$early/quality_reports/26-12-02-net_gate/evaluation/checkpoint_98304.pt"
python scripts/eval_net_gate.py "$ckpt" "$REPRO/single/holdout" --task NetGate --first-seed 41000 --episodes 100
python scripts/eval_net_gate.py "$ckpt" "$REPRO/single/video" --task NetGate --first-seed 41001 --episodes 1 --video-seed 41001
for spec in 'NetGateDouble double 52000' 'NetGateTriple triple 54000' 'NetGateTripleLoaded triple_loaded 54000'; do
  read -r task variant hold <<< "$spec"
  ckpt="$early/quality_reports/26-12-02-net_gate_course/$variant/evaluation/selected.pt"
  for method in "$ckpt" zero straight-zero; do
    label=${method##*/}
    python scripts/eval_net_gate.py "$method" "$REPRO/course/$variant/holdout/$label" \
      --task "$task" --first-seed "$hold" --episodes 100 --batch 25
  done
  python scripts/eval_net_gate.py "$ckpt" "$REPRO/course/$variant/video" \
    --task "$task" --first-seed "$hold" --episodes 1 --video-seed "$hold"
done
```

### 三门异宽变队形

空网和预置球分别使用 `NetGateFormation` 和 `NetGateFormationLoaded`。1.75 m 中门预训至 32,768 帧，再从该检查点续训至累计 65,536 帧，中门宽度改为 1.60 m。正式评估统一使用中门净宽 1.60 m。[恢复门宽实测与阶段配置](../quality_reports/README.md#早期结果恢复)

```bash
for spec in 'NetGateFormation empty 81' 'NetGateFormationLoaded loaded 82'; do
  read -r task variant seed <<< "$spec"
  dst="$REPRO/formation/$variant"
  mkdir -p "$dst"
  python scripts/measure_net_gate_formation.py "$dst/widths.csv" --task "$task" --width 1.60 --runs 2
  python scripts/test/check_net_gate_formation.py --task "$task" --envs 4
  train_net "$task" "$dst/warmup" 32768 "$seed" 16 \
    'task.gate_widths=[3.6,1.75,3.6]' eval_interval=-1 +eval_at_start=false
  train_net "$task" "$dst/final" 65536 "$seed" 16 \
    'task.gate_widths=[3.6,1.60,3.6]' eval_interval=-1 +eval_at_start=false \
    "resume=$dst/warmup/wandb/latest-run/files/checkpoint_32768.pt"
  for frames in 49152 65536; do
    python scripts/eval_net_gate.py "$dst/final/wandb/latest-run/files/checkpoint_$frames.pt" \
      "$dst/development/$frames" --task "$task" --suite development --first-seed 71100 --episodes 20
  done
done
```

```bash
for spec in 'NetGateFormation empty' 'NetGateFormationLoaded loaded'; do
  read -r task variant <<< "$spec"
  dst="$REPRO/formation/$variant"
  ckpt="$early/quality_reports/26-12-02-net_gate_formation/$variant/evaluation/selected.pt"
  python scripts/eval_net_gate.py "$ckpt" "$dst/holdout/mappo" --task "$task" --first-seed 72100 --batch 25
  for mode in expanded compressed adaptive; do
    python scripts/eval_net_gate.py zero "$dst/holdout/$mode" --task "$task" \
      --formation-mode "$mode" --first-seed 72100 --batch 25
  done
  python scripts/eval_net_gate.py "$ckpt" "$dst/video" --task "$task" --first-seed 72100 --episodes 1 --video-seed 72100
done
```

### 窄门后定时装载与球体物理台架

`NetGateLoading` 训练的是定时释放条件下的运动残差。固定试件和断绳台架是独立的物理测试。 [装载回归与冻结评估](../quality_reports/26-12-02-net_gate_loading/README.md) · [断绳台架](../quality_reports/26-12-04-breakaway_rope/README.md)

```bash
dst="$REPRO/loading"
for spec in success:1 success:4 missed:1 dropped:1 early:1 ball_gate:1; do
  IFS=: read -r scenario workers <<< "$spec"
  python scripts/test/check_net_gate_loading.py "$dst/checks/$scenario-$workers" --case "$scenario" --envs "$workers"
done
train_net NetGateLoading "$dst/train" 65536 94 16 \
  task.centered_frames=16384 eval_interval=-1 +eval_at_start=false
for frames in 16384 49152 65536; do
  python scripts/eval_net_gate.py "$dst/train/wandb/latest-run/files/checkpoint_$frames.pt" \
    "$dst/development/$frames" --task NetGateLoading --suite development --first-seed 75400 --episodes 16 --batch 16
done
```

```bash
dst="$REPRO/loading"
ckpt="$ARCHIVE/26-12-02-net_gate_loading/evaluation/selected.pt"
python scripts/eval_net_gate.py "$ckpt" "$dst/holdout/mappo" --task NetGateLoading --first-seed 76100 --batch 25
python scripts/eval_net_gate.py zero "$dst/holdout/zero" --task NetGateLoading --first-seed 76100 --batch 25
python scripts/eval_net_gate.py "$ckpt" "$dst/video" --task NetGateLoading --first-seed 76100 --episodes 1 --video-seed 76100

python scripts/test/check_ball_support_physics.py "$REPRO/ball-support"
python scripts/test/check_breakaway_rope.py "$REPRO/breakaway-rope" --video
```

### 双门时标跟踪与 L1–L4 三维机动

基础时标策略分为空网和载球两套。L1–L4 课程从这两套归档权重继续训练，默认顺序为 `crest`、`s_left`、`reversals`、`helix`。评估中 `old` 载入基础时标权重，`new` 从套件输出目录的 `training/<载荷>/checkpoint.pt` 读取。复测归档课程时，按下例把冻结权重复制到该位置。若已在同一输出目录完成新训练，保留新权重以进行对照。 [双门时标复现与选模](../quality_reports/26-12-04-net_gate_trajectory/README.md#复现) · [L1–L4 全部工况和压力测试](../quality_reports/26-12-04-net_gate_maneuvers/README.md#冻结验收与复现)

```bash
dst="$REPRO/trajectory"
python scripts/test/test_net_gate_trajectory.py
for spec in 'NetGateTrajectory empty 821' 'NetGateTrajectoryLoaded loaded 822'; do
  read -r task variant seed <<< "$spec"
  train_net "$task" "$dst/$variant/train" 76800 "$seed" 15 \
    task.env.num_envs=20 eval_interval=-1 +eval_at_start=false
  for frames in 19200 76800; do
    python scripts/eval_net_gate.py "$dst/$variant/train/wandb/latest-run/files/checkpoint_$frames.pt" \
      "$dst/$variant/development/$frames" --task "$task" --suite development --first-seed 81600 --episodes 12 --batch 12
  done
done
```

```bash
dst="$REPRO/trajectory"
for spec in 'NetGateTrajectory empty' 'NetGateTrajectoryLoaded loaded'; do
  read -r task variant <<< "$spec"
  ckpt="$ARCHIVE/26-12-04-net_gate_trajectory/selection/$variant/selected.pt"
  for method in "$ckpt" legacy-zero zero; do
    label=${method##*/}
    if [[ $label == selected.pt ]]; then label=mappo; fi
    python scripts/eval_net_gate.py "$method" "$dst/holdout/$variant/$label" \
      --task "$task" --first-seed 86400 --episodes 100 --batch 25
  done
  python scripts/eval_net_gate.py "$ckpt" "$dst/playback/$variant" --task "$task" \
    --first-seed 86400 --episodes 1 --video-seed 86400
done
python scripts/report_net_gate_trajectory.py "$dst"
```

```bash
# 新训课程与归档复测分别写入各自目录
python scripts/test/test_net_gate_maneuvers.py
python scripts/run_net_gate_maneuvers.py "$REPRO/maneuvers-retrain" --stage train
dst="$REPRO/maneuvers"
for variant in empty loaded; do
  mkdir -p "$dst/training/$variant"
  cp "$ARCHIVE/26-12-04-net_gate_maneuvers/training/$variant/checkpoint.pt" "$dst/training/$variant/"
done
python scripts/run_net_gate_maneuvers.py "$dst" --stage holdout --method zero --method old --method new
python scripts/run_net_gate_maneuvers.py "$dst" --stage video
for stage in holdout video; do
  python scripts/run_net_gate_maneuvers.py "$dst" --stage "$stage" --payload loaded \
    --kind figure_eight --reduced-load-envelope --gentle-eight
done
python scripts/report_net_gate_maneuvers.py "$dst"
```

### 高竖直速度与悬球承接

高竖直速度的主结果使用零残差，`--equal` 加入等高对照，`--old` 调用冻结的 L1–L4 策略。下方分别给出 Hummingbird 基线及 `DifferentialUAV` 的悬球测试命令。两者使用 Lee 零残差。 [高竖直速度参数和完整套件](四机绳网高竖直速度轨迹实验.md#学习残差与复现) · [悬球力学模型和判据](../quality_reports/26-12-07-net_suspended_ball/README.md)

```bash
dst="$REPRO/vertical"
python scripts/test/test_net_gate_vertical.py
python scripts/test/check_net_gate_trajectory_reset.py "$dst/reset/C20_short-loaded.json" \
  --vertical --profile C20_short --envs 4 --loaded
python scripts/run_net_gate_vertical.py "$dst" --profile A12 A15 B13 B16 C16 C18 C20 C20_short C20_high_bank --stage holdout
python scripts/run_net_gate_vertical.py "$dst" --profile A15 B16 C20 C20_short --stage holdout --equal
python scripts/run_net_gate_vertical.py "$dst" --profile C20 C20_short --stage holdout --old
python scripts/run_net_gate_vertical.py "$dst" --profile A15 B16 C20 C20_short C20_high_bank --stage video
python scripts/report_net_gate_vertical.py "$dst" --baseline "$ARCHIVE/26-12-04-net_gate_maneuvers"

dst="$REPRO/suspended-ball"
python scripts/test/test_suspended_ball_physics.py
python scripts/eval_net_suspended_ball.py "$dst/static" --static
python scripts/eval_net_suspended_ball.py "$dst/tilted" --batch 20 --seed 99600 --override trajectory.mid_vz_m_s=1.4
python scripts/eval_net_suspended_ball.py "$dst/equal" --batch 20 --seed 99600 --override trajectory.mid_vz_m_s=1.4 \
  --override trajectory.pitch_deg=0 --override trajectory.roll_deg=0
python scripts/eval_net_suspended_ball.py "$dst/video" --video --seed 99600 --override trajectory.mid_vz_m_s=1.4
python scripts/eval_net_suspended_ball.py "$dst/no-contact" --video --override trajectory.mid_vz_m_s=1.4 --override trajectory.mid_y_m=1.7
python scripts/eval_net_suspended_ball.py "$dst/challenge" --video --override trajectory.mid_vz_m_s=1.4 --override trajectory.mid_height_m=3.36
```

```bash
dst="$REPRO/suspended-differential"
frozen="$ARCHIVE/26-12-09-net_suspended_ball_differential/frozen.json"
python scripts/run_suspended_ball_boundary.py "$frozen" "$dst/holdout" --batch 20 --seed 99700
python scripts/run_suspended_ball_boundary.py "$frozen" "$dst/video" --seed 97120 --video \
  --case baseline --case speed5 --case combined_pitch27 --case no_contact
python scripts/run_suspended_ball_boundary.py "$frozen" "$dst/video" --seed 99704 --video --case combined_pitch28
python scripts/report_suspended_ball_boundary.py "$dst"
```

### 柱林穿越与双机型回放

旧分行柱林与二维随机柱林使用不同的地图格式和评估脚本。两者主方法均为已知地图规划加 Lee 零残差。二维柱林数值复测读取每档 20 张冻结图，双机型录像读取开发代表图。从头生成地图时使用 `--generate-only`，原种子扫描范围和筛选统计见实验报告。 [分行柱林](../quality_reports/26-12-07-net_forest/README.md) · [二维随机柱林](../quality_reports/26-12-08-net_forest_random/README.md) · [双机型任务和录像规格](../quality_reports/26-12-08-net_forest_random_rotors/README.md)

只重录自研机高难代表回合时，直接执行以下命令。`--video-success-tail 8` 在成功终止后额外记录 8 秒悬停。

```bash
python scripts/eval_net_forest_random.py "$REPRO/differential-high-video" \
  --airframe differential --difficulty high --speed conservative \
  --map-file "$ARCHIVE/26-12-08-net_forest_random/development/high/maps.json" \
  --video --video-success-tail 8
```

```bash
python scripts/test/test_net_forest.py
python scripts/measure_net_forest_random.py "$REPRO/random-forest/measurement"
row_forest="$ARCHIVE/26-12-07-net_forest"
random_forest="$ARCHIVE/26-12-08-net_forest_random"
for level in low medium high; do
  dst="$REPRO/random-forest"
  mkdir -p "$dst/holdout/$level" "$dst/development/$level"
  cp "$random_forest/holdout/$level/maps.json" "$dst/holdout/$level/"
  cp "$random_forest/development/$level/maps.json" "$dst/development/$level/"
  for speed in conservative fast; do
    python scripts/eval_net_forest.py "$REPRO/row-forest/holdout/$level/$speed" \
      --difficulty "$level" --speed "$speed" --map-file "$row_forest/maps/$level/maps.json" --trace
    python scripts/eval_net_forest_random.py "$dst/holdout/$level/$speed" \
      --difficulty "$level" --speed "$speed" --map-file "$dst/holdout/$level/maps.json"
  done
  for spec in 'hummingbird fast' 'differential conservative'; do
    read -r airframe speed <<< "$spec"
    extra=()
    if [[ $level == high ]]; then extra=(--video-success-tail 8); fi
    python scripts/eval_net_forest_random.py "$REPRO/rotors/$airframe/$level-adaptive" \
      --difficulty "$level" --airframe "$airframe" --speed "$speed" \
      --map-file "$dst/development/$level/maps.json" --video "${extra[@]}"
  done
done
for spec in 'hummingbird fast' 'differential conservative'; do
  read -r airframe speed <<< "$spec"
  python scripts/eval_net_forest_random.py "$REPRO/rotors/$airframe/high-expanded" --difficulty high \
    --airframe "$airframe" --speed "$speed" --formation expanded \
    --map-file "$random_forest/development/high/maps.json" --video
done
for mode in expanded compressed adaptive; do
  python scripts/eval_net_forest_random.py "$REPRO/random-forest/development/high/$mode-fast" \
    --difficulty high --speed fast --formation "$mode" \
    --map-file "$random_forest/development/high/maps.json"
done
python scripts/report_net_forest.py "$REPRO/row-forest"
python scripts/report_net_forest_random.py "$REPRO/random-forest"
```

用下面的命令独立复查二维地图的生成与筛选。生成结果中的 `maps.json` 包含选中地图和拒绝记录。复测报告中的结果时使用上面的归档地图。

```bash
for spec in 'low 26210000' 'medium 26310000' 'high 26410000'; do
  read -r level seed <<< "$spec"
  python scripts/eval_net_forest_random.py "$REPRO/generated-maps/$level" \
    --difficulty "$level" --seed "$seed" --maps 20 --max-candidates 12000 --generate-only
done
```

### 柱林提速验收更正

速度验收窗口从网心越过林区入口开始，到整队后缘越过林区出口结束。原场地首轮提速的最高林内瞬时速度为 3.47 m/s，该回合未完整通过。所有试跑在林区内连续达到 4.75 m/s 的时间均为 0 s。加长缓冲区的三个完整通过回合在林区外达到约 5.45–5.47 m/s，这些结果仅用于说明开阔段的速度响应。原提速归档目前位于系统回收站，以下命令使用仍在仓库内的原代表地图复现原场地首轮提速对照。 [原代表地图与判据](../quality_reports/26-12-08-net_forest_random/README.md)

```bash
for level in low medium high; do
  for speed in 3 4 5; do
    python scripts/eval_net_forest_random.py "$REPRO/forest-speed/same-map/$level-$speed" \
      --airframe differential --difficulty "$level" --speed conservative \
      --map-file "$ARCHIVE/26-12-08-net_forest_random/development/$level/maps.json" \
      --override "forest.open_speed_m_s=$speed" --override forest.restricted_speed_m_s=1.45
  done
done
python scripts/report_net_forest_speed.py "$REPRO/forest-speed"
```

### DifferentialUAV 悬球高速试验

悬球速度采用首次有效接触前一步的网心三维速度。名义步长以 20 个新匹配起点评估。8 ms 复测使用单个匹配起点，报告记载接触到断绳的时延与接触模型计算的峰值压入深度。 [悬球事件表](../quality_reports/26-12-09-net_suspended_ball_speed/events.csv)

```bash
ball="$ARCHIVE/26-12-09-net_suspended_ball_speed"
bout="$REPRO/suspended-speed"
for stage in baseline development holdout fine controls video; do
  bash "$ball/command.sh" "$stage" "$bout"
done
python scripts/report_suspended_ball_boundary.py "$bout"
python scripts/verify_net_speed_video.py "$bout/video-verification.json" \
  "$bout/video/vx415_pitch8" "$bout/video/split45" "$bout/video/runup_500" "$bout/video/runup_525"
```

### 悬球高速承接的 MAPPO 奖励对照

保持 40 g 球、悬点、0.45 N 断绳阈值及原任务判据，冻结一条实测约 4.57 m/s 的参考轨迹。将首次有效接触前一物理步的网心三维速度严格大于 4.5 m/s、且原任务完整通过作为联合指标。20 个匹配留出起点上，Lee 零残差、原奖励 MAPPO 和分阶段奖励 MAPPO 在 16.13 ms 下分别为 17/20、19/20 和 19/20，在 8 ms 下分别为 17/20、13/20 和 13/20。8 ms 下三组均达到速度、归因断绳和连续承托判据，失败回合均在承托确认后掉球。 [实验报告、配置与逐回合数据](../quality_reports/26-12-09-net_suspended_ball_mappo_speed/README.md) · [通过回放](../quality_reports/26-12-09-net_suspended_ball_mappo_speed/video/staged-pass/vx435_long/episode.mp4) · [相同起点 8 ms 掉球回放](../quality_reports/26-12-09-net_suspended_ball_mappo_speed/video/staged-8ms-fall/vx435_long/episode.mp4)

```bash
mappo_ball="$ARCHIVE/26-12-09-net_suspended_ball_mappo_speed"
dst="$REPRO/suspended-mappo"
for stage in baseline development train select holdout holdout-fine reset reward-controls; do
  bash "$mappo_ball/command.sh" "$stage" "$dst"
done
bash "$mappo_ball/command.sh" replay "$dst" staged 104214 staged-pass
bash "$mappo_ball/command.sh" replay-fine "$dst" staged 104214 staged-8ms-fall
python scripts/report_suspended_ball_mappo_speed.py "$dst"
```

### 悬球承接的球高与三维起点泛化

在原静止悬球场景内，球高从 3.10–3.70 m 采样，四机绳网整体起点按前后、左右和高度偏移随机化。每个并行环境分别设置悬绳平衡静长和连续参考。在相同的 60 个独立留出组合上，Lee 零残差、原奖励 MAPPO 和分阶段奖励 MAPPO 在约 16.13 ms 下均为 60/60，8 ms 下为 56/60、57/60、58/60。每个方向的 ±0.05 m 球高偏差与 0.02 m 绳网位置噪声对照中，三组均为 60/60。这一速度范围在约 2.0 m/s，状态来自仿真。 [训练与指定场景推理命令](../quality_reports/26-12-10-net_suspended_ball_generalization/README.md) · [留出结果与回放](../quality_reports/26-12-10-net_suspended_ball_generalization/results.md)

## 论文研究路线

1. **协同穿越与轨迹跟踪。** 以整队扫掠判据、异宽多门路线和预置载荷为实验基础，说明参数化轨迹、编队约束和学习残差各自的作用。在相同轨迹、初始状态和判据下比较控制方法。报告通过率及其区间估计、位置和速度误差、最小门净空、最小机间距及恢复时间，保留首次超限时刻。
2. **柔性绳网形态与控制边界。** 研究速度、载荷与编队姿态对网面形态的影响。对同一网心轨迹分别改变队形参考，用网面法向、下垂、投影面积、绳端偏差和耦合饱和统计解释形变。重点评估高速段和姿态响应的时间重合，以及长爬升平台和高倾角工况的首个失效条件。耦合力按仿真模型中的诊断量报告。
3. **独立惰性载荷的接触与载荷转移。** 保留定时释放、固定台架、无接触飞越和预置载荷作为对照。`DifferentialUAV` 的约 4.48 m/s 同速俯仰对照在名义步长下分别为 20/20 和 1/20，说明需要将接触前运动状态和网面几何共同纳入分析。下一阶段应量化接触力、悬绳张力与球网相对运动，扩大步长及接触参数敏感性评估的样本量。 [悬球基线](../quality_reports/26-12-07-net_suspended_ball/README.md) · [高速接触和恢复时序](../quality_reports/26-12-09-net_suspended_ball_speed/README.md)
4. **学术表述与证据对应。** 现阶段可围绕“载荷与队形约束下的四机柔性绳网协同穿越”撰写论文，量化跟踪能力、瓶颈可达性及首个失效指标。若纳入悬球承接结果，需明确物理建模假设、场地条件、重复性及适用范围，并独立报告 `DifferentialUAV` 实验结果。

## 归档索引

实验目录采用 `YY-MM-DD-实验名称`，日期取原始代表视频生成日，无视频的固定试件实验取数据生成日。同日各阶段按首次代表结果顺序列出。结果、检查点以及重制视频保存在对应阶段目录。 [实验目录与视频索引](../quality_reports/README.md)
