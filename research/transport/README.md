# 四机携网运输

## Stage 5–6：名义载荷放行与未知载荷运输

本轮是独立运输，不训练抓捕策略。先按下文启用 Isaac Sim 4.1 环境，使用新的批次目录 `root`（下含 `logs/episodes/planner/diagnostics/video` 五个平级目录），`empty` 指同连接 D 的空网证据目录。源数据只读。使用 `--contact-model smooth`、默认 `--payload-mass .2`，已有标定及预测也必须为同物理的 smooth 版。C++ 预测从 60 条边逐边恢复法向记忆，逐子步记录有效承托。历史 7 通道文件不能作为 smooth 预测输入。

在已有通过独立审计的 marginarc、tight、arcbase 参考和标定产物上，三小圆示例：

~~~bash
route=paper-circle
name=loaded-$route-2
python -m research.transport.dynamic "$root" loaded "$route" 2 "$root/planner/hcircle/$name" --refine "$root/planner/marginarc/$name" --optimize-bends
python -m research.transport.connector_series "$root" loaded "$route" 2 marginarc 7450000 7550000 --stage compare --method sharing --contact-model smooth --empty-evidence "$empty"
python -m research.transport.connector_series "$root" loaded "$route" 2 marginarc 7350000 7550000 --stage develop --method sharing --contact-model smooth --empty-evidence "$empty"
python -m research.transport.connector_series "$root" loaded "$route" 2 marginarc 7350000 7550000 --stage review --method sharing --contact-model smooth --empty-evidence "$empty"
~~~

F/G 是原参考的 allocated/sharing，H/I 是改进参考的 sharing/wrench。三维和八字分别用 tight→hspatial、arcbase→height。八字可在优化时加 `--weak-turns .065 .060`，之后基于该输出单独用 `--refine <目录> --turn-span .20 .30 .035` 在第一、第三弯前 0.20 s 增加局部展宽。三个数是提前量、时间宽度（秒）和单侧距离（米）。不移动网心目标或更改计分时钟。复核必须有 10 例开发及通过的预测；复核另用 10+10 例 2 ms 和前 5 例 1 ms，重跑不得复用复核号。

~~~bash
python -m research.transport.run hover --mode loaded --preload --net msd --attachment-profile D --contact-model smooth --payload-split check --base 7700000 --count 9 --soft-seat --reset-check --ms 2 --output "$root/episodes"
for params in 'paper-circle marginarc sharing blend' 'spatial hspatial wrench relief' 'figure-eight asymmetric sharing liftblend'; do
    read -r route variant method trim <<< "$params"
    extra=()
    if [[ $route == spatial ]]; then extra+=(--center-route); fi
    python -m research.transport.payload_series "$root" "$route" "$variant" "$method" "$empty" develop || break
    python -m research.transport.run "$route" --mode loaded --level 2 --planner dynamic-minco --net msd --preload --attachment-profile D --contact-model smooth --calibration "$root" --empty-evidence "$empty" --lead .18 --preview 3 --method "$method" --variant "$variant" --review "${extra[@]}" --payload-split develop --soft-seat --observer S4 --load-trim preview --base 7710000 --count 9 --ms 2 --output "$root/pilots" || break
    python -m research.transport.load_response "$root" "$route" "$variant" "$method" || break
    python -m research.transport.payload_series "$root" "$route" "$variant" "$method" "$empty" develop --load-trim "$trim" || break
done
python -m research.transport.payload_series "$root" acceptance "$empty"
~~~

使用 Bash，以上循环是从已完成名义复核的新批次开始的命令。若已生成响应表，不要重复运行预瞄和拟合。八字最终选用 `asymmetric`（在 `height2` 基础上调整四弯四机指令），不是早期 H/I 对照的 `height`。三路线统一 S4 规则：第 625 拍用估重和网面下垂选预瞄与水平加速度补偿，增益 0.60、限幅 1.5 m/s²。仅用每路线开发前 9 例的仿真真值拟合响应表；飞行只读观测、参考及表系数。三维另用重载下探，八字在偶数弯前同步抬升。验收入口先检查全部开发对照和三条名义复核，记录路线设置，再执行三条路线配对验收。

低档诊断使用预瞄命令，改为 `--output "$root/low-speed" --diagnostic-level 1`（或 0），保持原 L2 路线、公共走廊及名义准入，只对时间轴等比例伸长并重算指令和审计，按低档难度单列。它不能替代原 L2 的验收。

每条路线单独放行。check 只做物理与传感诊断。统一缓冲是四机同步下降再恢复，既不施加托底力也不清除越线。develop 为 7710000 起 18 例，另测偏差与遮挡；test 为 7720000 起 90 例，前 18 例预先配对，用 1 ms 重跑 S4 和 2 ms 重跑 S0。只在最终选择已固定后执行 test，不用 test 调参。无异常时可断点续跑；已中止或有重复分配的批次不会自动跳过。S0 固定先验，S1 已知物理参数，S2 估重，S3 另有位置辅助，S4 仅机群、吊索和八个网点。归档的真值用于物理、诊断和评分，不是盲测输入。录像用 `--video`，必须从空网整形开始，`live.json` 记录首次失败、预定结束和全片解码。

`episodes.csv` 的 `arrived` 是全时实际过点及末段停稳承托，`passed` 是首失败锁分后的严格指标；旧 `delivered` 含历史失托锁存，不用来代替实际运到。缺完整行程的误差进入最差排序。激励 probe 的 `passed` 使用悬停速度阈值，不是机动安全指标，另查失败列和子步承托。

### 18 N/s 修正版复测（slew18）

初版只审计规划力，预测卸载可能让实际分配指令变化过快。当前 `dynamic-minco + smooth + D` 搭配 `sharing` 或 `wrench` 自动启用限速。按每拍四角指令差除以 8 ms 检查 18 N/s，浮点容差 0.001 N/s；张紧和推力硬约束优先，冲突越界锁分。它不是物理接触力的变化率。初版 772 系列只做诊断。修正版重新开发、复核，`retest` 固定使用 7730000–7730089。两组编号均已使用，复跑是复现，不能再当新盲测。

以下从仓库根目录、已初始化的 Isaac Sim 4.1 Bash 环境执行。只复用已核验的标定、参考和开发响应表；原批次不写入。不要与其他 Isaac 任务并行。只想看结果时直接读原批次 `slew18/diagnostics/*-retest-*.json`。

~~~bash
set -eo pipefail
src="$PWD/quality_reports/26-12-27-net_transport_stage56"
empty="$PWD/quality_reports/26-12-26-net_transport_3n/D"
root=$(mktemp -d "quality_reports/$(date +%y-%m-%d)-stage56-replay-XXXXXX")
mkdir -p "$root"/{logs,episodes,planner,diagnostics,video}
ln -s "$src/diagnostics/parallel/model" "$root/model"
ln -s "$src"/episodes/loaded-probe-* "$root/episodes/"
ln -s "$src"/diagnostics/parallel/diagnostics/{loaded-72{3,4}0000.json,{static,decay,stress}-loaded.csv} "$root/diagnostics/"
ln -s "$src/diagnostics/indi-response-v4" "$root/diagnostics/"
ln -s "$src"/planner/{height2,hspatial,marginarc,load-response,minco,dynamics-v6.so,indi-response-v6.so} "$root/planner/"
for params in 'paper-circle marginarc sharing blend 7360000 7560000' 'spatial hspatial wrench relief 7361000 7561000' 'figure-eight asymmetric sharing liftblend 7362000 7562000'; do
    read -r route variant method trim dev review <<< "$params"
    for stage in develop review; do
        python -m research.transport.connector_series "$root" loaded "$route" 2 "$variant" "$dev" "$review" --stage "$stage" --method "$method" --contact-model smooth --empty-evidence "$empty"
    done
    python -m research.transport.payload_series "$root" "$route" "$variant" "$method" "$empty" develop --load-trim "$trim"
done
python -m research.transport.payload_series "$root" retest "$empty"
python -m research.transport.transport_results "$root" "$root/diagnostics/compare-final.csv"
~~~

## 3 N 连接复核（仅纯运输）

`cfg/task/NetTransport.yaml` 中 `attachment_profiles` 按每角定义。默认 A 保持 20 N/m、0.50 N·s/m、2 N、分配上限 1.8 N。B 只把传力上限改成 3 N；C 再改为 30 N/m、0.61 N·s/m；D 再把规划和分配上限改成 2.5 N。`--attachment-profile D` 不改变网内绳边、120 mm 失败线、45 mm 重叠硬停或 0.60 m 机距。全阶回放在 110 mm 提前预警，另记实际预测越线时刻。`--payload-mass` 单位 kg，默认 0.2。不同物理配置分目录，不跨组借用复核或规划证据。L4 是 3.8 m/s、6.458 m/s² 三小圆；Stage 5 是协同控制对照，不是 L5 速度档。

先按下一节设置 Isaac 环境。在空目录 `root` 下创建 `logs`、`episodes`、`planner`、`diagnostics`，运行 `python -m research.transport.check_minco "$root/planner"`。每种模式先做 `hover --mode "$mode" --net msd --preload --attachment-profile D --reset-check --base 7100000 --count 10 --output "$root/episodes"`（载物另加 `--shared-nodes`），再用 `bash research/transport/connector_probes.sh "$root" "$mode"` 做激励、配对悬停和模型验证。标定、仿真和参考必须使用同一连接配置。

下例以载物 L3 为例。`dynamic` 从标定记录读取物理参数。先求解再细化，离线通过不等于实飞通过。`connector_series` 使用 `sharing`、预瞄 3 拍、前馈超前 0.18 s，按 2 例小试、10 例开发、20+5 例独立复核执行。使用新编号，不覆盖失败结果。载物需要同档空网开发与预测通过；小圆 L3、L4 还分别要求本组 L2、L3 通过配对复核。

~~~bash
name=loaded-paper-circle-3
python -m research.transport.dynamic "$root" loaded paper-circle 3 "$root/planner/marginarc-raw/$name" --bend-floor 3.34 --window-target --bridge-corridor
python -m research.transport.dynamic "$root" loaded paper-circle 3 "$root/planner/marginarc/$name" --refine "$root/planner/marginarc-raw/$name" --attitude-filter .065
python -m research.transport.connector_series "$root" loaded paper-circle 3 marginarc 7320300 7520300
~~~

直线制动为 `brake-line 0 shaped`。空网三小圆 L2、L3 用 `wide`（细化 `--preload-scale 1.05`），L4 同样细化后用 `tangentbrake`（两拍水平沿程修正）。载物 L2 同上例 L3，把档位换为 2，弯速软目标改为 3.23；L4 为 3.53，细化输出到 `retimed`，两端回正时间为 0.85 s。小圆 `--bridge-corridor` 约束两个连接弯，另加 `--payload-corridor` 才会把网心和估计载荷走廊纳入全部 14 段。小试、开发、复核、录像也可分别用 `--stage pilot|develop|review|video`。本批独立起号空网 7510200、7510300、7510500，载物 7520500、7520300、7520400。用同一批次目录内的 `flight.lock` 串行调度，不在旧结果里重复跑同一编号。

**Stage 5。** D 组八字和载物三维的 1 s 指令预测使用 `indi-response-v4`：增加推力方向响应及加速度历史，初态为 301 维。先独立检查 60+10+10 个激励，再检查小试和开发飞行。整段放飞前回放仍按原模型在 1/0.5 ms 两档筛查，不能拿短窗结果替代。空网三维先用 `rounded`（默认求解、默认细化）完成开发。以下命令只在新批次运行一次。

~~~bash
python - "$root" <<'PY'
from pathlib import Path
import sys
from research.transport.flight import validate_response
root = Path(sys.argv[1])
for mode in ('empty','loaded'):
    checks = validate_response(root,root,mode)
    assert not any(result['rejected'] for result in checks.values()), checks
PY
name=loaded-spatial-2
python -m research.transport.dynamic "$root" loaded spatial 2 "$root/planner/steadyloop-raw/$name" --bend-floor 3.24 --window-target --bank-smoothing --payload-corridor --tracking-margin --corridor-margin .10 --lean-ratio .67
python -m research.transport.dynamic "$root" loaded spatial 2 "$root/planner/steadyloop/$name" --refine "$root/planner/steadyloop-raw/$name" --attitude-filter .065
python -m research.transport.connector_series "$root" loaded spatial 2 steadyloop 7321200 7521600
~~~

三维 `--corridor-margin .10` 将规划走廊向内收紧 10 cm，细化时吊索回正时间 0.45 s；计分走廊不变。八字 L2 将求解选项换为 `--bend-floor 3.28 --window-target --bank-smoothing`，空网 `turns` 细化 `--attitude-filter .05`，载物 `smootharc` 使用 3.24 和 `.085`，另加四分之一幅的离线机端修正。两种模式均先验证各自的参考。

三维反向改用 `.16` 内缩求解至 `tight-raw`，其余沿用 `steadyloop-raw`。以下只生成候选；先看 `audit.json`，被拒的不飞。`guarded` 读取 `tight`，`bankfilter` 读取同名规划，两者仅在 1 s 指令预测中提前至 2.60 N 预警，实飞仍限 3 N。

~~~bash
name=loaded-spatial-2
python -m research.transport.dynamic "$root" loaded spatial 2 "$root/planner/tight/$name" --refine "$root/planner/tight-raw/$name" --attitude-filter .065 --duration-scale 1.035
python -m research.transport.dynamic "$root" loaded spatial 2 "$root/planner/bankfilter/$name" --refine "$root/planner/tight-raw/$name" --attitude-filter .14 --duration-scale 1.035
python -m research.transport.connector_series "$root" loaded spatial 2 guarded 7321800 7521900
~~~

八字 `turnbrake` 在原 25 个节点上调时。空网 `coast` 使用同一计划，在剩余 3.25 至 2 s 渐退前馈；`braketrim` 只从开发起号 7312300 的镜像对估算水平指令响应，使用 `turns`、`nettrim` 的差值估计，`turnbrake`、`coast` 的差值检查方向，再按 `coast` 2/1 ms 的平均偏差修正首弯以后的指令。要求相同计划且无安全失败，未停稳的开发对只用于诊断。独立复核不参与拟合。载物 `prebank` 在调时后再最小化四角规划力峰值。

~~~bash
name=empty-figure-eight-2
python -m research.transport.dynamic "$root" empty figure-eight 2 "$root/planner/turnbrake/$name" --refine "$root/planner/turns/$name" --turn-delay .02
name=loaded-figure-eight-2
python -m research.transport.dynamic "$root" loaded figure-eight 2 "$root/planner/prebank/$name" --refine "$root/planner/smootharc/$name" --turn-delay .05 --entry-scale 1.005 --trim-bank
python -m research.transport.connector_series "$root" loaded figure-eight 2 prebank 7322200 7523300
~~~

开发镜像对用 `--stage pilot`，空网起号 7312300、载物 7322200。单独的 1 ms 开发对用 `python -c "from research.transport.connector_series import flight,Path; flight(Path('$root'),'empty','figure-eight',2,'coast',7312300,2,1,False)"`；未过线时返回非零，先读 CSV。空网 `turns`、载物 `smootharc` 必须先有原始小试，后续修正才能读取。载物八字 `sharing` 要求空网 `turns` 开发通过，`allocated` 要求空网 `coast` 同控制器开发通过。

以下用于复现本批，不是新物理放行依据。空网 `halftrim` 只施加上述 `braketrim` 水平修正的 50%。三维 `verticaltrim` 使用 `tight` 参考，竖向修正由 `guarded` 开发十例产生，不使用复核；`reversal` 另将中部两节点时间倍率设为 1.012，重算七次多项式。`reversalguard` 仅将离线指令预警提前至 2.50 N。八字 `tensionarc` 把规划预张力倍率改至 1.05，`spreadarc`、`earlyspread`、`fullspread` 在此基础上对两侧机组施加相反的横向加速度，依次为两弯展网、提前 0.45 s、四弯均提前，峰值 0.45 m/s²。`widespread` 两弯提高至 0.8 m/s²。`holdspan` 尝试全程每水平轴 0.4 m/s² 向外指令。`--stage video` 用 76xxxxx 单例，不参与复核。近网结接触力不连续的诊断见本批 `contact_check.py`，修复接触模型前暂停新增载物放飞。

~~~bash
python -m research.transport.connector_series "$root" empty figure-eight 2 halftrim 7313500 7513900
python -m research.transport.connector_series "$root" loaded spatial 2 verticaltrim 7321800 7523700
name=loaded-spatial-2
python -m research.transport.dynamic "$root" loaded spatial 2 "$root/planner/reversal/$name" --refine "$root/planner/tight/$name" --turn-delay .012
python -m research.transport.connector_series "$root" loaded spatial 2 reversal 7321800 7524700
name=loaded-figure-eight-2
python -m research.transport.dynamic "$root" loaded figure-eight 2 "$root/planner/tensionarc/$name" --refine "$root/planner/smootharc/$name" --turn-delay .05 --entry-scale 1.001 --trim-bank --preload-scale 1.05
python -m research.transport.connector_series "$root" loaded figure-eight 2 earlyspread 7322200 7524600
~~~

`--stage compare` 仅跑 5 个 2 ms 对照场景，起号 74xxxxx；分别用 `--method allocated` 和 `--method sharing`，固定参考、镜像、起点、载荷偏移。载物各需要本方法对应的空网开发和预测证据。`--stage sample` 用于非名义质量（`--mass 0.1` 或 `--mass 0.3`，起号 733xxxx），5 个 2 ms 与其中前 2 个 1 ms。另建质量目录，分别完成两档悬停、`bash research/transport/connector_probes.sh "$mass_root" loaded 0.3`、重新求解参考。`--empty-evidence "$root"` 仅复用同物理参数的空网开发记录，不得借用载物成绩。批次内的 `mass.sh` 是当次调度脚本，包含固定目录，不要对已有结果重跑。

## 6×6 对称受拉网：诊断入口

只做纯运输，不是捕捉训练。默认 `hybrid` 保留旧 D6 和 25 边闭环；`--net msd --preload` 为独立 36 节点、60 条受拉边，采用静力初形，网边 80 N/m、0.2 N·s/m。四角仍用 20 N/m、0.5 N·s/m、2 N 限幅。安放自由方块前整形 3 s，正式重置只相切安放一次。录像从正式重置起拍。不要用旧 ARX 的通过标志放行新网。下面从仓库根目录使用 Isaac Sim 4.1 的 Python，在**全新**目录执行；耗时较长，各命令依次运行。

~~~bash
export ISAACSIM_PATH=$HOME/.local/share/ov/pkg/isaac-sim-4.1.0
source "$ISAACSIM_PATH/setup_conda_env.sh"
export DISPLAY= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD:$PYTHONPATH"
out=$(mktemp -d "quality_reports/$(TZ=Asia/Shanghai date +%y-%m-%d)-net_msd_transport-XXXXXX")
mkdir -p "$out/diagnostics" "$out/video"
python -m unittest discover -s tests
python -m research.transport.check_minco "$out/planner"
python -m research.transport.bench quality_reports/26-12-23-net_minco_transport "$out/diagnostics/multi"
for mode in empty loaded; do
  python -m research.transport.run hover --net hybrid --mode "$mode" --base 7100000 --count 10 --reset-check --output "$out/episodes"
  for ms in 2 1; do
    python -m research.transport.run hover --mode "$mode" --net msd --preload --base 7100000 --count 10 --ms "$ms" --reset-check --output "$out/episodes"
  done
  python -m research.transport.run probe --mode "$mode" --net msd --preload --design transport --base 7100000 --validation-base 7200000 --count 10 --batches 12 --output "$out/episodes"
  python -m research.transport.run probe --mode "$mode" --net msd --preload --design transport --base 7210008 --count 4 --decay --output "$out/episodes"
  python -m research.transport.identify --physics-model --net msd --mode "$mode" --batch "$out"
  python -m research.transport.stress "$out" "$mode" "$out/diagnostics/stress-$mode.csv"
  python -c "from research.transport.prediction import check_decay,Path;check_decay(Path('$out'),'$mode')"
done
~~~

`probe` 的 12 批共 120 个场景，前后各 60；按编号生成 X、Y、升降、镜像转弯、对角高差、直线制动与衰减，每类各 10 个。CSV 中 `passed` 仍是旧悬停阈值，**不能作为运动通过数**；安全看 `first_failure`、`failures`，预测看 `model/msd/<mode>/windows.json` 和逐场景 CSV。窗口起点从 4 s 开始，间隔 40 ms，时长 1 s。measured 用后续实测绳端作规定边界；planned 只使用窗口开始及之前的实测状态、后续预定机端位置曲线。载物预测器为独立 C++ 刚体与绳段接触近似，不是 PhysX。压力试验为规定端点运动，不是完整路线。

低幅验证不代表急转可飞。下列命令做**离线候选诊断**；保留被拒绝方案，不自动下发。受限分配离线回放另用 `python -m research.transport.diagnose <原网小圆目录> "$out/diagnostics/allocator"`。视频命令中的 `--count 1` 不计入验证。

~~~bash
for mode in empty loaded; do
  for pair in brake-line:0 paper-circle:0 paper-circle:1 paper-circle:2 spatial:2 figure-eight:2; do
    route=${pair%:*}; level=${pair#*:}; name=$mode-$route-$level
    python -m research.transport.dynamic "$out" "$mode" "$route" "$level" "$out/planner/curves/$name"
    python -m research.transport.dynamic "$out" "$mode" "$route" "$level" "$out/planner/terminal/$name" --refine "$out/planner/curves/$name"
  done
done
python -c "from research.transport.dynamic import Path,command_replay,write; root=Path('$out'); write(root/'diagnostics/command-replay.json',{folder.name:command_replay(root,folder) for folder in (root/'planner/terminal').iterdir()})"
python -m research.transport.run --suite screen --net msd --output "$out/episodes"
for net in msd hybrid; do
  extra=(); if [ "$net" = msd ]; then extra=(--preload); fi
  common=(probe --mode loaded --net "$net" "${extra[@]}")
  python -m research.transport.run "${common[@]}" --design symmetry --base 7220000 --count 10 --output "$out/diagnostics/$net"
  python -m research.transport.diagnose --symmetry "$out/diagnostics/$net"/loaded-probe-* "$out/diagnostics/symmetry-$net.csv"
  python -m research.transport.run "${common[@]}" --design transport --base 7600000 --count 1 --video --output "$out/video"
done
~~~

方向对照用同一起点、持续 2.5 s 的 0.12 m 位置脉冲，0–3 槽依次为 +X、−X、+Y、−Y，4–7 槽为 ±X 运动配世界 X 偏置 −3/+3 mm，8–9 槽重复 +X。按角点映射逆旋转后和 0 槽比较 4.5 s 起的四角力幅值；饱和数按含饱和子步的控制周期计，不代表饱和持续毫秒数。不是全场景旋转或正式路线验证。

`--suite screen` 仅列旧批拒绝原因，不产生开发或独立复核成绩。`--net msd` 禁止套用旧规划器。新轨迹在原 228 通道后追加：228:232 绳端伸长峰值，232:236 限幅前角力峰值，236:238 网边误差及边力峰值，238:286 四组端点位置（世界系）、末节质心速度、端点速度、角节点速度，286:394 节点速度。力和端点取自末次施力前，位置观测在积分后。另存 `origins`、`conditioning.npz`、载物 `contact.npz` 及激励 `inputs.npz`。旧批次不一定有扩展字段。

## 共享节点接触修正版（载物）

复用只读的空网开发证据和已通过静态、压力、预测的修正载物标定。新输出另建目录，不在旧批次补写。下列单次示例从仓库根目录、在上述 Isaac 环境执行，换路线时不要混用参考或控制器。

~~~bash
empty=quality_reports/26-12-25-net_transport-h813ix
fixed=$empty/shared
dest=$(mktemp -d "quality_reports/$(TZ=Asia/Shanghai date +%y-%m-%d)-net_replay-XXXXXX")
mkdir -p "$dest/planner"
ln -s "$PWD/$fixed/diagnostics" "$dest/diagnostics"
for item in minco guided swept; do ln -s "$PWD/$fixed/planner/$item" "$dest/planner/$item"; done
loaded=(--mode loaded --net msd --preload --planner dynamic-minco --shared-nodes --calibration "$fixed" --empty-evidence "$empty")
python -m research.transport.run paper-circle "${loaded[@]}" --variant guided --method predictive --level 1 --base 7600100 --count 1 --video --output "$dest/video"
python -m research.transport.run paper-circle "${loaded[@]}" --variant swept --method separated --level 2 --lead .18 --preview 3 --base 7303600 --count 2 --output "$dest/episodes"
~~~

飞行入口从输出目录的父目录读取规划及本批证据。复核另加 `--review --rotate-payload`，三维另加 `--center-route`，并在本批先完成同配置的开发和预测。仅初态随场景同旋，起飞后仍是自由接触。`--method separated` 在预测分配基础上增加成对避近。

三维载物双路径规划示例（只做离线筛查，不能据此宣布达标）：

~~~bash
key=loaded-spatial-2
python -m research.transport.dynamic "$dest" loaded spatial 2 "$dest/planner/windowed/$key" --calibration "$fixed" --bend-floor 3.21 --reserve .13 --lean-ratio .67 --payload-corridor --window-target
python -m research.transport.dynamic "$dest" loaded spatial 2 "$dest/planner/retimed/$key" --calibration "$fixed" --refine "$dest/planner/windowed/$key" --duration-scale 1.024 --attitude-filter .065 --trim-bank
python -m research.transport.run spatial "${loaded[@]}" --variant retimed --method separated --level 2 --base 7304400 --count 2 --plan-only --output "$dest/screens"
~~~

`--payload-corridor` 同时惩罚网心和估计载荷位置偏离公共路径，不绑定方块。`--window-target` 在三维或八字弯段用 51 个 8 ms 采样的滑窗近似选取法向加速度最大的区域，仅影响规划代价，不改计分。`--duration-scale` 可将通过筛查的空网八字 L2 参考延时至 L1，也可对已收敛的载物滑窗方案作同档重定时；重新生成四角力与四机参考、复查全部约束。

续试各配置只按标签选择已有的规划目录，不自动筛选成绩：

| 任务 | 参考、控制及关键参数 |
|---|---|
| 三小圆 L1 对照 | `--variant guided --method allocated` 或 `--method predictive`，7302320 起各 10 例 |
| 三小圆 L2 改进 | `--method separated --lead .18 --preview 3`。对 `uniform` 求解结果分别加 `--duration-scale 1.006`（reservearc）、`--duration-scale 1.012`（marginarc）或 `--entry-scale 1.018`（entryarc）。三者均用 `--attitude-filter .05 --trim-bank --relief` 重新密采与两档回放 |
| 空网三小圆 L3 | `--variant tangentbrake --method separated --lead .18 --preview 3` 在 `wide` 参考上加反向一拍的水平沿程前馈。正向对照用 `alongtrack`。需要同控制器空网 L2 复核 |
| 载物三维 L2 | 上述 retimed 命令在求解时加 `--tracking-margin`，目录改为 lagged → lagref。水平位置偏移近似 −0.012 v − 0.008 a（开发组实测拟合，SI 单位），只用作规划代价 |
| 八字 L1 | 空网 `dilated`，载物 `compensated` 或 `windowarc`，均 `--method separated --preview 3`。后者用弯窗规划和半量共同加速度修正 |
| 四角协同卸载 | `--method sharing`：叠加等总量的差动卸载，不向松弛或已无余量的角转移，需单独通过同控制空网开发与两类预测 |

八字平滑版：载物 L1 求解加 `--bend-floor 2.82 --reserve .12 --window-target --bank-smoothing`，细化用 `--duration-scale 1.009 --attitude-filter .069 --trim-bank --relief`，空网 dilated、载物 smootharc 用 `--method separated --lead .2 --preview 3`。只通过回放不等于飞行达标。

小圆 L2 局部重定时例子（全新 dest，先执行本节设置与链接命令）。首四段时长乘 1.018，第五段连续衔接，其余不变；重新求 MINCO 系数，不改变几何航点。以下函数只用于新批，不重复覆盖开发样本。录像复测用单独目录。

~~~bash
key=loaded-paper-circle-2
python -m research.transport.dynamic "$dest" loaded paper-circle 2 "$dest/planner/entryarc/$key" --refine "$empty/planner/uniform/$key" --calibration "$fixed" --entry-scale 1.018 --attitude-filter .05 --trim-bank --relief
circle=(paper-circle "${loaded[@]}" --variant entryarc --method separated --level 2 --lead .18 --preview 3)
trial() { python -m research.transport.run "${circle[@]}" --base "$1" --count "$2" --output "$dest/episodes" "${@:3}"; }
trial 7303600 2
~~~

确认小试安全并对新目录做下节 `check_tracking` 后，运行 `trial 7303620 10` 并检查该十例的两类预测；再执行 `trial 7303620 5 --ms 1`。开发通过后固定候选，复核依次使用 `trial 7507300 10 --review --rotate-payload`、`trial 7507310 10 --review --rotate-payload`、`trial 7507300 5 --review --rotate-payload --ms 1`。开发实录：`python -m research.transport.run "${circle[@]}" --base 7303620 --count 1 --ms 1 --video --output "$dest/video"`。复看原 swept 配对片需先有本批同配置开发和预测，再加 `--review --rotate-payload --base 7507202 --count 1 --video`，分别取两档步长。

保持复核批量实录：`python -m research.transport.run "${circle[@]}" --base 7507300 --count 5 --ms 1 --review --rotate-payload --video --output "$dest/video"`。仅录第 0 个环境，保留全部环境的轨迹、计分和场景表，不补计复核。检查日志无 PhysX 写入错误，核对 `live.json`、首行 CSV 及解码帧数。相同计划不能保证真实状态逐帧重现。

协同卸载版：上例将目录和 variant 改为 `reservearc`、`--entry-scale 1.018` 改为 `--duration-scale 1.006`、方法改为 `--method sharing`。先单独完成 `wide` 同控制器空网 7303700 两例与 7303720 十例开发、两类预测，再做载物 7303600、7303620 两批与同编号 1 ms 前五例。空网独立复核起号 7503400，载物 7507400，均拆为 10+10 和首五例配对，只有载物加 `--rotate-payload`。

逐角越限回放：`python -m research.transport.diagnose "$dest" "$dest/diagnostics/first-attachment.csv" --prelimit`。输出文件须不存在。仅用开发区间内的载物动态参考轨迹，以首次安全失败为绳端超限的时刻为窗口终点。分别重放已知绳端边界与仅给计划指令的 1000、400、200、80、40 ms 预测；`peak_mm` 包含周期末检查，`substep_mm` 仅含各角施力前读数。失败回溯不能用作独立预警准确率。

### 协同卸载的三小圆 L3

只在 `wide` 空网和 `reservearc` 载物各自 L2 复核通过后推进对应分支。空网在 `wide` 的 L3 规划上执行 `--variant tangentbrake --method sharing --lead .18 --preview 3`，开发 7306900 两例、7306920 十例与预测，独立复核从 7506500 起。载物必须有同方法、同参数空网 L3 开发和预测证据。以下从与 L2 相同的新批次执行，保留不同候选目录。

~~~bash
key=loaded-paper-circle-3
solve3() {
    local raw="$dest/planner/$1/$key" refined="$dest/planner/$2/$key"
    shift 2
    python -m research.transport.dynamic "$dest" loaded paper-circle 3 "$raw" --calibration "$fixed" --bend-floor 3.32 --reserve .055 "$@" &&
    python -m research.transport.dynamic "$dest" loaded paper-circle 3 "$refined" --refine "$raw" --calibration "$fixed" --attitude-filter .05 --trim-bank --relief
}
solve3 thirdreserve reservearc
solve3 window3 window3ref --window-target
solve3 room3 room3ref --window-target --corner-margin .015
solve3 bridge3 bridge3ref --window-target --corner-margin .015 --bridge-corridor
~~~

初版实际复用了已有 `thirdreserve` 原解，使用新接触模型重新细化和回放。只对细化后审计通过的候选执行 `python -m research.transport.run paper-circle "${loaded[@]}" --level 3 --variant reservearc --method sharing --lead .18 --preview 3 --base 7307000 --count 2 --output "$dest/screens" --plan-only`；检查输出 `audit.json` 无拒绝项后才去掉 `--plan-only` 并改用 `--output "$dest/episodes"`。变体 `room3ref`、`bridge3ref` 用同一组场景单独跑。未通过小试不做独立复核。

## 动态 MINCO 续试（对称网）

用上面的 Isaac 环境。`cal` 为已有标定、静力、频率、压力和独立预测结果的只读批次，`out` 是新批次，先运行 `check_minco`。下例按模式建高幅验证、求解并生成独立密采审计；只对通过者飞行。`guided` 是批次内存放参考的目录名，不是控制器。保留失败目录，重算用新目录。直线与 L0 三小圆优先回归，再到 L1。

~~~bash
cal=quality_reports/26-12-24-net_msd_transport-8RmjQb
for mode in empty loaded; do
  for base in 7230000 7240000; do
    python -m research.transport.run probe --mode "$mode" --net msd --preload --design maneuver --base "$base" --count 10 --output "$out/episodes"
    python -c "from research.transport.prediction import Path,maneuver_check; maneuver_check(Path('$out'),'$mode',$base)"
  done
  name=$mode-paper-circle-1
  python -m research.transport.dynamic "$out" "$mode" paper-circle 1 "$out/planner/guard/$name" --calibration "$cal"
  python -m research.transport.dynamic "$out" "$mode" paper-circle 1 "$out/planner/guided/$name" --calibration "$cal" --refine "$out/planner/guard/$name"
done
common=(paper-circle --level 1 --variant guided --net msd --preload --planner dynamic-minco --calibration "$cal" --lead .19)
fly() { python -m research.transport.run "${common[@]}" --mode "$1" --base "$2" --count "$3" --output "$out/episodes" "${@:4}"; }
fly empty 7302200 2
fly empty 7302220 10
fly loaded 7302300 2
fly loaded 7302320 10
~~~

每次小试确认安全后再跑 10 例；载物入口检查同路线同档位、同控制器的空网开发成绩。对每个完成的开发目录设置 `folder`，执行 `python -c "from research.transport.flight import Path,check_tracking; print(check_tracking(Path('$out'),Path('$folder')))"`。按 40 ms 间隔预测 1 s，1 ms 全阶积分。机端指令预测不读未来实测；1.85 N 是预警线，不改 2 N 连接限幅。误报见 `planned.csv`。实测端点回放仅验证网模型。`--method predictive` 使用同一逐机参考与规划法向、分配前向预警和切向制动，需要单独开发及复核；不把控制器耗时算成规划耗时。

复核要求同配置 10 例开发和两类预测通过。示例：`fly empty 7502000 10 --review`、`fly empty 7502010 10 --review`、`fly empty 7502000 5 --review --ms 1`，载物用独立编号。镜像按场景奇偶换角，航向按场景种子旋转初始机网编队、逐机命令和四角力。载荷安放方向仍为世界坐标系，按真实盒体接触计算。非复核录像命令：`python -m research.transport.run "${common[@]}" --mode loaded --base 7600100 --count 1 --video --output "$out/video"`。

`delivered` 仅看是否持续托住并在末段抵达、停稳，不清除原安全失败。`original_passed` 按自身参考计分；`passed` 另需公共检查点顺序通过。公共路线由原航点与切向、加速度作五次插值，三小圆连接段按半圆弧长加纵向差估时，首尾按弦长的 1.25 倍估时；每 20 cm 一点，网心及载物均须进入 45 cm，载物沿用 −0.187 m。三小圆、三维反向、八字各取 3、3、4 个独立弯段，每段按参考法向加速度最大的 51 个连续控制采样选窗，取实测均值。成功率和整组 RMSE 需分别过线。

新增对照：

- 载物 L1：按上述 2、10 例流程给空网和载物都加 `--method predictive`。双重预测通过后，`fly loaded 7502100 10 --review --method predictive --rotate-payload`，再运行 7502110 的 10 例及 7502100 的前 5 例 `--ms 1`。`--rotate-payload` 使方块初始朝向与机网同旋，偏心仍按场景采样；相切搜索和真实接触均用盒体局部坐标。省略此参数则保持世界朝向，两种测试不能合并。`--preopen` 是独立的安放试验：整形时每轴向外多指令 22 cm，安放后平滑收回，另做开发检查。
- 空网 L2：按路线生成和审计候选。三小圆 `--preview 3` 仅将四机指令超前 3 个控制周期，起止平滑，不移动计分时钟。`--variant wide` 是对同一优化结果在 `--refine` 时加 `--preload-scale 1.05` 的独立对照，必须重新审计。三维和八字分别用输出目录 `tilted`、`lemniscate`；先 `--plan-only` 查验，后小试和开发。目录名不代表已通过。

### 高档复跑与对照

用前述环境与只读标定批次。下面用已有规划系数重放，避免重新求解变成另一个方案。新输出是独立子目录；已有场景的复跑**不增加样本数**。不要用已拒绝的候选绕过检查。完整结果及实际目录见批次 README。

~~~bash
out=quality_reports/26-12-25-net_transport-h813ix
cal=quality_reports/26-12-24-net_msd_transport-8RmjQb
common=(--planner dynamic-minco --net msd --preload --calibration "$cal" --output "$out/replays")
review() {
  local base=$1; shift
  python -m research.transport.run "$@" "${common[@]}" --review --base "$base" --count 10 &&
  python -m research.transport.run "$@" "${common[@]}" --review --base "$((base+10))" --count 10 &&
  python -m research.transport.run "$@" "${common[@]}" --review --base "$base" --count 5 --ms 1
}
review 7502100 paper-circle --mode loaded --level 1 --variant guided --method predictive --rotate-payload
review 7503100 paper-circle --mode empty --level 2 --variant wide --preview 3
review 7504100 spatial --mode empty --level 2 --variant rounded --center-route
review 7505000 figure-eight --mode empty --level 2 --variant direct --preview 3 --indi-response
review 7505200 figure-eight --mode empty --level 2 --variant direct --preview 2 --lead .18 --method separated --indi-response
review 7507100 paper-circle --mode loaded --level 2 --variant swept --preview 3 --lead .18 --method separated --rotate-payload
review 7506000 paper-circle --mode empty --level 3 --variant wide --preview 3
~~~

L3 要求相同控制器与配置的小圆 L2 有唯一的 10+10+5 成绩、配对场景和逐点一致的规划；重复复核请另建批次，不要在原目录重复生成同一编号。三维路线加 `--center-route` 将整条路线绕场地中心旋转，起终点间距仍为 24 m。八字 `--indi-response` 只改离线机端水平响应，不改飞行。新批次中用 `validate_response(root,source,'empty')` 复查 60+10+10 个机端输入，再用 `check_tracking(root,folder,indi=True)` 检查开发组，二阶结果分目录保留。

载物 L2 在 `research.transport.dynamic` 求解时用 `--bend-floor` 对弯速不足加代价，`--reserve` 给每角合力均值留余量，`--modal-scale` 只缩放求解坐标；均不改变计分。在 `--refine` 阶段，`--trim-bank` 依据密采张力峰值微调倾网比例，`--attitude-filter` 为法向平滑秒数，`--relief` 用标定初态全阶回放的超伸长调四角相对高度，再做力矩、密采和机端回放检查。八字 L1 的 `compensated` 还用两轮离线误差修正共同加速度，冻结到 plan.npz，不能读取待测轨迹。方法 `separated` 比 `predictive` 多一项成对接近预判，按当前相对速度前推 0.22 s，距 0.70 m 内施加相反加速度，原 0.60 m 失败线不变。先做同配置空网开发和预测，再跑载物。

## 独立纯运输（Stage 0–5）

显式指定 `--mode empty|loaded` 进入独立 `NetTransport`，不走捕捉、补偿释放或强化学习。空网不创建方块。载物在正式回合前先运行 3 s 空网整形，方块此时在地面；按实测 60 条网边求首次相切高度，在回合重置时放置一次。此后仅施加接触作用、反作用及力矩，不锁定位姿。悬停 4 s 后连续观察 5 s；路线从第 5 s 起飞，结束再观察 2 s。分批同步初始化载物，不支持载物异步局部重置。

从仓库根目录使用 Isaac Sim 4.1 对应的 Python，另需 Eigen、C++17、SciPy 和作者本地 `~/.cache/marts/lib`（`bd4c850`）。`research.marts.build` 生成三/四机点载荷回归用导出器（编译需 `libyaml-cpp-dev`，旧版导出器需备份后重建以修正积分步长初始化）；四机柔性网单独编译 [net_minco.cpp](../../omni_drones/planning/cpp/net_minco.cpp)。不复制上游库。

```bash
export ISAACSIM_PATH=$HOME/.local/share/ov/pkg/isaac-sim-4.1.0
source "$ISAACSIM_PATH/setup_conda_env.sh"
export DISPLAY= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD:$PYTHONPATH"
out=$(mktemp -d "quality_reports/$(date +%y-%m-%d)-net_minco_transport-XXXXXX")
test -x ~/.cache/marts/export || python -m research.marts.build
python -m research.transport.check_minco "$out/planner"
for mode in empty loaded; do
  python -m research.transport.run hover --mode "$mode" --count 10 --output "$out/episodes"
  python -m research.transport.run probe --mode "$mode" --count 20 --output "$out/episodes"
  python -m research.transport.identify "$out/episodes/$mode-probe-"* --mode "$mode" --output "$out/model"
done
python -m research.transport.run paper-circle --mode empty --planner joint-minco --method inverse --lean 1.12 --level 3 --count 2 --output "$out/episodes"
python -m research.transport.run spatial --mode empty --planner joint-minco --method inverse --lean 1.12 --level 2 --count 1 --video --output "$out/video"
python -m research.transport.rescore "$out" "$out/valid-prefix.csv"
```

`paper-circle` 直接调用作者 `traj_small_circle`，保留 14 段航点；原速度和加速度用于初始化而不是固定约束。`spatial` 经过七个三维点，`figure-eight` 采样 25 个点。`--plan-only` 只做离线诊断。`--sustained` 对内段低速额外惩罚。`--reset-check` 先扰动再重置并检查读回。`--video` 默认单场景，仅动态 MINCO 的 `--review` 可按原批量录首个场景；`--ms 1` 切换步长，控制周期不变。

`smooth` 是相同航点的分段平滑插值对照，`center-minco` 优化中心曲线，`joint-minco` 增加四角内力，公共力按网与载荷总质量解析平衡；角点编号为左上、右上、左下、右下（世界 X 向右，Y 向上），力为吊索对网的力。`allocated` 用原双环 INDI 分配，`coordinated` 增加姿态带宽、预瞄和共模反馈，`inverse` 使用合力方向生成逆摆前馈，`balanced` 再加倾斜与差动卸载。`--lean` 是前馈等效长度（m）。这些是**开发诊断**：局部闭环辨识不等于高机动验证，姿态和柔性形变尚非独立优化变量，规划筛查不能代替实测。

复跑本轮载物 L0 小圆（先生成模型，`out` 同上）。直线加减速用 `brake-line`。`--review` 在原航点相对起点的坐标上旋转和镜像，并在起步时逐渐施加单机水平指令偏差，非直接移动绳端。空网 L0 的 20 并行批次重置失败，复跑请用 `--mode empty`、每批 10 例，起始编号依次为 6400000、6400010。空网 L1 加速诊断改用 `--level 1 --sustained --pace 60`，复核编号 6500000、6500010。1 ms 取首批相同编号的前五个。不要用复核样本调参。

```bash
common=(paper-circle --mode loaded --planner joint-minco --method balanced --lean 1.12 --level 0 --sustained --pace 15)
python -m research.transport.run "${common[@]}" --base 6300000 --count 10 --output "$out/episodes"
python -m research.transport.run "${common[@]}" --base 6400000 --count 20 --review --output "$out/episodes"
python -m research.transport.run "${common[@]}" --base 6400000 --count 5 --review --ms 1 --output "$out/episodes"
python -m research.transport.run "${common[@]}" --base 6300000 --count 1 --video --output "$out/video"
```

每次生成独立目录。`trace.npz` 中 `data` 按控制时刻、环境、通道排列：0:12 网心与载荷位置速度，12:18 法向与接触力，18:26 四角高度和竖向力，26:30 绳端/网边/重叠/间距，30:39 锁存失败，39:48 网心 PVA，48:72 四角力和力臂，72:96 四机实测和指令位置，96:204 节点位置，204:216 绳端相对位置，216:222 分配目标、残差及回退，扩展通道 222:228 为秩、条件数及旋翼饱和标记。早停的 `prefix_rms` 不能与完整回合 RMSE 混排。录像与批次分别计分，历史调试批次优先使用 `rescore` 按首个安全失败重算。

在已有批次上只读复查 1 s 预测误差，不重新拟合、不更新权重。每 40 ms 用连续两帧状态初始化，递推 25 步，输入只取已知的参考速度、加速度及对角高度指令差。只用于整段运动无安全失败的批次，不能拿部分回合冒充全批。以下是三组小圆复核，依次为空网 L0、载物 L0、空网 L1。

```bash
batch=quality_reports/26-12-23-net_minco_transport
python -m research.transport.identify "$batch"/episodes/empty-paper-circle-{164540,165033}-* --mode empty --check-model "$batch/model/validation"
python -m research.transport.identify "$batch"/episodes/loaded-paper-circle-162548-* --mode loaded --check-model "$batch/model/validation"
python -m research.transport.identify "$batch"/episodes/empty-paper-circle-{164907,165335}-* --mode empty --check-model "$batch/model/validation"
```

## 历史托举与运输对照

从[仓库根目录初始化环境](../README.md)。`run.py` 运行双环 INDI 和四角受限分配，不训练策略。`transfer.py` 是早期托举和卸载对照，不是主入口。

```bash
out=$(mktemp -d "quality_reports/$(date +%y-%m-%d)-net_transport-XXXXXX")
python -m research.transport.run straight --config straight --base 5101000 --count 3 --output "$out"
python -m research.transport.analyze "$out"/straight-*.csv
python -m research.transport.run turn --config turn --base 5100480 --count 10 --output "$out"
python -m research.transport.run s --config s_curve --count 10 --output "$out"
```

不写 `--config` 时沿用旧入口默认值。指定后依次应用 [baseline](configs/baseline.yaml)、所选路线文件、命令行显式参数。`straight` 是直线回归，`turn` 是中档单弯开发参数（含 80 ms 绳端预判），`s_curve` 是初档 S 弯起点，均不代表独立验收通过。场地默认 `open`。`--ms 1` 切换复核步长，配对比较给 `analyze` 两份同场景 CSV。

原生录像由同一入口启用，保留原批次的 `--base`、`--count` 和参数，指定其中一个场景。按实际重跑结局标注，计分终止后继续实录至预定结束。

```bash
python -m research.transport.run straight --config straight --base 5101000 --count 3 --record-scene 5101000 --output "$out"
```

| 代码 | 职责 |
|---|---|
| [run.py](run.py) → [setup.py](setup.py) | 参数、场景、托举、卸载、制动 |
| [net_routes.py](../../omni_drones/planning/net_routes.py) | 轨迹、测量窗和可行性检查 |
| [net_transport.py](../../omni_drones/controllers/net_transport.py) → [net_indi.py](../../omni_drones/controllers/net_indi.py) | 跟踪、防摆、四角分配和旋翼控制 |
| [evaluation.py](evaluation.py) | 普通运行与 [record.py](record.py) 共用的计分循环 |
| [analyze.py](analyze.py) | 同名 JSON 和 CSV 的完整性、成功数、误差及安全失败 |

历史结果见 [开阔场地复测](../../quality_reports/26-12-23-net_open_transport/开阔场地四机运输复测_26_12_23.md)。
