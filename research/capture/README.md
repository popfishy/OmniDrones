# 捕捉研究对照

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
