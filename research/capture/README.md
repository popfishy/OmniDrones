# 捕捉研究对照

## 同场双模式：已知地图主线与未知地图对照

在仓库根目录加载 Isaac Sim 4.1 的 sim 环境。场景、测量、捕捉、力分配、双环 INDI、逐子步扫掠和评分共用；不需要 PPO。下面的对照固定物理 2 ms、控制 8 ms、同一批三连错位窄口。若历史 Stage 5–6 已移走，`NET_TRANSPORT_PLANNER` 指向归档里实际含 `minco` 和参考的目录，不是 `slew18` 下可能失效的绝对软链。

~~~bash
conda activate sim
export ISAACSIM_PATH=$HOME/.local/share/ov/pkg/isaac-sim-4.1.0
source "$ISAACSIM_PATH/setup_conda_env.sh"
export PYTHONPATH=$PWD:$PYTHONPATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NET_TRANSPORT_PLANNER=$PWD/../OmniDrones-Archive/2026-12-30/quality_reports/26-12-27-net_transport_stage56/planner
out=$(mktemp -d quality_reports/net-modes-XXXXXX)
common=(--planner P2 --phase-gain .065 --align --rebound --catch-relief --approach-mode balanced --anticipatory --ms 2 --terrain slalom --base 14020000)
python -m research.capture.autonomous.run "$out/A" "${common[@]}" --map-mode known --forest-pace 3 --count 16 --seconds 80
python -m research.capture.autonomous.run "$out/B" "${common[@]}" --map-mode unknown --policy B2 --flying-join --detour --agile 3 --count 16 --seconds 80
python -m research.capture.autonomous.lidar_review "$out/A" "$out/B" --csv "$out/paired.csv"
~~~

- **A**：`known.py` 从障碍物几何、预测接管点和终点搜索 XY × 展开/紧凑构型，后端联合优化时间、位置、四角内力、偏航和双轴边长，再核验限速、扫掠和接管。可加 `--events goals.json`，内容如 `[{"time":23,"goal":[-8,26,3.2]}]`，时间单位为秒，目标为世界坐标米。异步改点先试直达，再用全图搜索；拒绝或超时保留旧计划，查 `events.json`。改点后的拼接不是每次重跑起飞前全量联合优化。
- **B**：`blind.py` 只给导航器延迟模拟测距回波，`lidar.py` 维护局部地图，`agile.py` 在已观测空间内滚动规划并留制动距离。旧命令省略 `--map-mode` 时，B0/B3 是全图可见的局部对照，不属于 A 或未知感知结果。
- `woodland.py` 生成两组仿真输入并复用记录逻辑；门位置标注仅供 `lidar_review.py` 事后评估。可将任一命令改为 `--count 1 --video` 单独原生跟拍。旧 `--through` 仍读 Stage 9 预建地图，与新随机场地坐标系不同，不可混用。

## Stage 8–9 自主穿林与完整任务

当前主线文档已统一归位至 [四机柔性绳网文档总览](../../docs/net_transport/00_总览与技术路线.md) 与 [当前方案与验收标准](../../docs/net_transport/02_当前方案与验收标准.md)（原 Stage 8–9 方案已归档至 [archive](../../docs/net_transport/archive/四机柔性绳网Stage8-9自主规划与完整捕捉运输方案.md)），不需要 PPO 权重。下方的 stage8.train 是旧的残差学习对照，不是新任务入口。使用 Isaac Sim 4.1，在仓库根目录加载 sim 环境和 setup_conda_env.sh，指定新的输出目录。以下示例复用本机 12 月 29 日生成的已知地图和预承托参考：

~~~bash
export PYTHONPATH=$PWD:$PYTHONPATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
batch=quality_reports/26-12-29-net_online_transport
out=$(mktemp -d quality_reports/net-mission-XXXXXX)
python -m research.capture.autonomous.execute "$batch/dev172" "$out/gui" --levels 2 --interactive
python -m research.capture.autonomous.execute "$batch/extra" "$out/districts" --levels 2 --index 7 --events quality_reports/26-12-29-net_replan_impact/distributed.json --seconds 122 --video
python -m research.capture.autonomous.run "$out/capture" --through "$batch/reviewmaps" --density 2 --planner P2 --phase-gain .065 --base 10810000 --count 9 --align --forest-pace 2.25 --rebound --catch-relief
python -m research.capture.autonomous.run "$out/replanned-3d" --through "$batch/reviewmaps" --density 2 --planner P2 --phase-gain .065 --base 10810000 --count 1 --align --forest-pace 2.25 --video --events quality_reports/26-12-29-net_replan_impact/capture-goals.json --seconds 70
~~~

第一条任务命令打开 Stage 8 原生俯视界面，左键重复改点，Return 返回，Hold 制动，End 退出。第二条按时间先续派两次、再途中改点八次；脚本只给目标，不给路径。指定时间从载荷落座后算，录像另含 3 s 准备。可用 `python -m research.capture.autonomous.events "$batch/extra" "$out/long.json" --levels 2 --index 7 --mode long` 另生成十个不同的跨区目标，使用 `--seconds 122` 留足时间；空间不足会报错，不回退到两点往返。

第三条执行 Stage 9 同场景开发对比。用 `--align` 整形空网调位，按九种载荷假设筛选交会动作和入口；`--rebound` 增加小球压力情景参与排序，`--catch-relief` 依据绳端伸长和估重调整卸载，`--forest-pace 2.25` 开启带预补偿的运输，设定的是速度上限而非实际均速。将这四项换成 `--expanded` 为旧策略。单场景用 `--count 1 --video`，全景蓝线为当前计划、橙线为网心实迹、红十字为当前目的地、黄圈为载荷。Stage 9 事件文件中时间从重置算，目标为世界坐标，入林前的请求延至入林后处理。

第四条复现 104 g 方块捕后连续三次改点的实录。Stage 8 的 `execute --video` 和 Stage 9 的 `run --through … --video` 默认使用斜上方三维广角跟随相机，也可显式指定 `--follow-3d`。镜头平滑跟随网心，捕捉时靠近、穿林时拉宽，橙线显示最近的实飞轨迹。仅降低树柱的显示高度，碰撞与扫掠检查不变。指定 `--overview` 可切回固定俯视全景。每条实录从重置开始，结束后全片解码核验，视频和记录分别为 `live.mp4`、`live.json`。

## Stage 7–8 联合随机化与残差 PPO

只在 Isaac Sim 4.1 运行。沿用下方 Stage 7 环境和 Stage 6 的只读规划结果，另需同一目录下的 `hspatial`、`height2` 和预承托对照的 `episodes`。以下均从仓库根目录执行。

```bash
out=$(mktemp -d quality_reports/$(date +%y-%m-%d)-net_stage78_generalization-XXXXXX)
python -m research.capture.stage8.diagnose --output "$out" --group D2
python -m research.capture.stage8.screen "$out/screen" --count 64
python -m research.capture.stage8.run --output "$out" --base 8840000 --count 18 --method M3 --route spatial
python -m research.capture.stage8.series "$out" --count 108
python -m research.capture.stage8.report "$out"
```

单独训练时使用 `python -m research.capture.stage8.train --output "$out" --method R2 --steps 500000 --count 108`，重复命令从该目录最新权重续至累计目标，不与同批次 `series` 并发写入。每批按真实几何重新构建场景，步数为有效的 16 ms 决策数。R1 使用原小范围、R2 联合随机化。两者共用 M3、234 维受扰观测和 GRU，输出四机独立 XYZ 加速度残差。开发对照可在 `run` 后追加 `--compare "$out/R1-13201/latest.pt" "$out/R2-13201/latest.pt"`，每例分别飞 M3、R1、R2。固定权重请将其复制到单独的评估目录，避免后续更新混淆版本。

固定控制参数时，给 `stage8.run`、`stage8.train` 和 `stage8.evaluate` 均传入同一个 `--control 目录/control.json`。例如 `{"fast_pitch_mm":65,"release_lead_ms":200,"bend_gain":0.7,"heave_gain":0.5}`：额外倾网随交会参考速度由 4.97 到 5.24 m/s 平滑增加，提前回平；弯道前馈按规划切向速度差生成，垂向卸载按规划的四机平均垂向加速度峰值与在线估重生成。不改计分参考或物理限制。省略参数复现初版。只做开发扫描时可改用 `--fast-pitch-mm 45 55 65 75 --release-lead-ms 200` 等单因素列表；不能与固定配置、训练、实录混用。若发生 45 mm 硬停，先查失败批的 `episodes.csv` 和 `stop-槽位.npz`（训练）或 `trace.npz`（评估），不将故障批用于学习。

单例实录指定 `--video --count 1 --base 场景号 --index 批内序号`，学习组另加 `--method R2 --checkpoint 权重路径`。原始飞行与实录计分分开；非训练批次使用 `stage8.run.replay(folder)` 读取评分参考和实测轨迹。预承托只有运输成绩，低速与空网不计高速。独立测试使用 `evaluate` 的复核门槛，未见 S 形不用于训练、调参或选模。每个独立场景号只使用一次；新实验应更换未使用的独立编号段。

### 复现跨路线预瞄补偿

本轮先在三个复杂路线的 M3 开发飞行上拟合水平跟踪误差，再用相同的模型与在线估重补偿各航向。拟合只读 8904000、8905000、8906000 各 18 例，不能传复核或验收数据。已选参数与权重合并在 `response/control.json`；用它重飞 R1 / R2 是换底层控制器，并非重新训练。以下命令依赖已有批次，输出另存：

```bash
src=quality_reports/26-12-27-net_stage78_generalization
out=$(mktemp -d quality_reports/$(date +%y-%m-%d)-net_stage78_response-XXXXXX)
python -m research.capture.stage8.response "$src/adaptive/fair" "$out/filter.json"
python -m research.capture.stage8.run --output "$out" --route figure-eight --base 8876000 --count 18 --fast-pitch-mm 65 --release-lead-ms 200 --lift-lead-ms 50 --heave-gain .5 --bend-gain .7 --response-model "$out/filter.json" --response-gain 0 .4 .8 1.2
python -m research.capture.stage8.run --output "$out" --method M3 --control "$src/response/control.json" --route figure-eight --base 8876017 --index 17 --count 1 --ms 2 --video
```

开发单因素测试：`--bow-mm` 只改变交会后前侧两机的高度脉冲，`--settle-gain` 只在末 3 秒对估计网心与参考的水平速度差施加限幅阻尼。新增的 `trace.npz` 中 `data[...,73:77]` 和 `data[...,77:81]` 分别是四角分配器判断的绷紧状态与可用推力余量（N），不是接触力。旧轨迹无这两列，计分不依赖它们。

## Stage 7 连续捕捉与运输

从仓库根目录使用 [Isaac Sim 4.1 环境](../README.md)。本轮是模型规划和闭环控制，不加载 MAPPO 权重。[reference.py](stage7/reference.py) 生成场景、带延迟目标测量和七次 MINCO 参考；[screen.py](stage7/screen.py) 用 C++ 全网预测初筛；[pickup.py](../../omni_drones/controllers/pickup.py) 用机网运动检测、动量估重、阻抗和偏载反馈；[transfer.py](stage7/transfer.py) 叠加三小圆入口，接续 Stage 6 预瞄。需保留 `quality_reports/26-12-27-net_transport_stage56/slew18/planner` 中的 minco、marginarc 和 load-response。

```bash
out=$(mktemp -d quality_reports/$(date +%y-%m-%d)-net_stage7-XXXXXX)
settings=quality_reports/26-12-27-net_stage7_capture/selected.json
params=(--speed 4.97 --height -.425 --pitch .16 --rise .35 --spread -.038 --intercept .0003 .1635 -.1713 -.4342 .51 .0061)
python -m research.capture.stage7.run --output "$out" --stage check --base 8100000 --count 9 --speed 2 --height -.52 --pitch .10 --rise .25
python -m research.capture.stage7.run --output "$out" --stage mission --base 8403000 --count 18 "${params[@]}"
python -m research.capture.stage7.run --output "$out" --stage mission --base 8403001 --count 1 --ms 2 --video "${params[@]}"
python -m research.capture.stage7.series "$out" develop "$settings" --stage generalization --level 3
```

单批入口还支持 `--stage empty|nominal|generalization`、`--ms 1`、`--variant 0…4`、`--stress bias|occlusion`。`--intercept` 六项依次是交会时纵向平移、整体升高、前后差动半幅、相对交会起时、过渡时长、附加高度。位置单位 m，时间单位 s。成功运行以日志中 `COMPLETE` 行为准。每批输出场景、设置、初始计划、物理和观测轨迹、逐例表；飞行中修正不写回初始计划。录像是单例独立重飞，不能替换原分数。

`series review` 在三类场景分别执行，`series acceptance` 仅在三组复核满足 [PLAN.md](../../PLAN.md) 后执行。已开封的固定编号不能再作为新方法的独立留出。`score.evaluate(folder)` 可离线重算；`arrived / actual / passed` 依次是按路线运到、达到该档速度且安全完成、严格通过。物理超限后继续运动不抵消失败。

## 早期捕捉实验

按[公共说明](../README.md)初始化环境。下列入口只显示参数，不训练、不打开留出集。

```bash
python -m research.capture.cube.study --help
python -m research.capture.generalization.series --help
python -m research.capture.adaptive.train --help
```

- [cube](cube/)：名义方块 MAPPO。`continuation.py` 处理续训，`audit.py` 处理物理、升档及验收证据，`record.py` 实录。旧批次的过期 `freeze` 不用于新实验。
- [generalization](generalization/)：`series.py` 按阶段启动 `run.py` 子进程，场景采样见 [scenarios.py](../common/scenarios.py)，多形状环境见 [net_domain_env.py](../../omni_drones/envs/transport/net_domain_env.py)。原权重为 `quality_reports/26-12-22-net_capture_cube/basic-bounded/786432.pt`。
- [adaptive](adaptive/)：`stability.py`、`preshape.py` 和 `train.py` 分别研究稳定性、预整形和时序残差。`analyze.py` 汇总，录像通过 `generalization.record` 启动。

使用新输出目录，历史批次只读。复算旧物理审计时须指定 `--output` 指向新文件。研究条件见 [方块方案](cube/PLAN.md) 与 [泛化方案](../../PLAN_generalization.md)。
