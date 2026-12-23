# 三机吊运复现与四机柔性网迁移

## Goal

执行记录：[三机闭环与原生实录](quality_reports/26-12-22-marts_reproduction/README.md) · [四机迁移、承接开发和训练](quality_reports/26-12-22-net_adaptive_capture/README.md)。本文件描述执行方法和计划预算，不表示每一项都已通过。

先在 Isaac Sim 4.1 检验 [Wang 等人](https://arxiv.org/abs/2501.15272)的三机规划与分布式双环 INDI，再按空网、预承托、接触前预整形、冲击柔顺、运输恢复、时序残差学习顺序迁移。仅做仿真。论文的绷紧索、点载荷假设不适用于开放柔性网。不能用吊运通过替代承接通过，也不能推断真实防护效果。

### A：三机复现

在仓库根目录运行。使用已配置 Isaac Sim 4.1 的 `sim` 环境，C++17、Eigen3、yaml-cpp、SciPy。两个上游工程独立缓存，不启动飞控或硬件节点。

```bash
conda activate sim
export DISPLAY= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m research.marts.build
git clone https://github.com/WwwangJJ/MARTS-Planner-ROS.git ~/.cache/marts/ros
git -C ~/.cache/marts/ros checkout --detach afdd684ae5d1262b612edcae090e05ec6641f487
python -m unittest tests.planning.test_marts tests.physics.test_cube_capture_contract tests.physics.test_cube_grid_contact tests.learning.test_recurrent_residual
python -m research.marts.reproduce --stage all
python -m research.marts.system quality_reports/$(date +%y-%m-%d)-marts_reproduction/system
```

已有缓存不重复克隆。规划库使用 `MARTS-Planner-Lib` 固定版本，临时编译去掉显示、修复 MINCO 空向量索引、增加边界状态及系数导出；不改上游检出。论文和公开 ROS 默认参数分开。`--stage planner` 仅导出示例审计，`smoke` 做悬停和名义运输，`all` 增加五档称重、12 档速度、4 档加速度、质量误差及自由空间航路。系统实验另做作者 S 弯点云及异步重规划。每次运行生成新目录。

录像：`python -m research.marts.record "$run" --case uncertainty_140 --mode P2`，其中 `run` 为本次 `all` 创建的子目录。对照用 `P1`。同名录像已存在时拒绝覆盖。

三机 320 g，索长 1.2 m，1 ms 物理、3 ms 控制。P0 无吊索补偿，P1 参考力，P2 双环增量反演。平衡误差 ≤2%、长度误差 ≤5 mm，名义 200 g、3.5 m/s 至少 9/10 安全完成且聚合 RMSE ≤10 cm。另需完成 P1/P2 对照、S 弯闭环和一次有效在线重规划。记录规划拒绝与执行失败，不用降低限制补齐表格。未获得的实机轨迹、物体和传感器参数注明替代条件；完整第三方规划比较不阻塞迁移。

### B：原网迁移

```bash
out=quality_reports/$(date +%y-%m-%d)-net_adaptive_capture/transfer
python -m research.transport.transfer empty --method lee --output "$out"
python -m research.transport.transfer empty --method outer --output "$out"
python -m research.transport.transfer loaded --method lee --output "$out"
python -m research.transport.transfer loaded --method coordinated --output "$out"
```

原四架 DifferentialUAV、开放网、吊索、Lee 内环、8 ms 控制。空网目标放在航路外。预承托专用实验由网面上方自由释放，不启用悬停补偿；不得修改正式承接任务的释放逻辑。记录自然稳定失败、稳定后首次失托、峰值和运输结局。对照共同、各角与协调外力修正，先验证空网是否恶化。正式预承托开发矩阵为三种形状 × 三种质量 × 三档速度 × 两组扰动，随后 60 个独立场景，目标 90%。未达标先诊断，不扩大捕捉训练。

自由落下 `loaded` 未建立可靠预承托。另设 `matrix` 从下方托起悬停目标，沿用首触释放。令目标底面初始高度为 3.10 m，8.8 s 之前必须已有连续 0.5 s 支撑，此后不得失托。航行峰速不作为捕捉达速证据。开发集固定 3110000 起；`brake`、`gain` 只筛选开发矩阵中的 250 g 样本，不在飞控中读取实际质量。`approach` 在同一批内比较托起曲线。全部分支只修改参考和电机控制输入。

```bash
for method in paired brake approach gain; do
  python -m research.transport.transfer matrix --method "$method" --base 3110000 --count 54 --lift 3.55 --bias .08 --output "$out"
done
for ms in 2 1; do
  python -m research.transport.transfer validation --method adaptive --base 3200000 --count 60 --lift 3.55 --bias .08 --ms "$ms" --output "$out"
done
```

改控制参数后须使用下一组未参与调试的编号，不在 3200000 重选。`python -m research.capture.adaptive.analyze "$two" "$one"` 传两份 CSV，按场景校验配对、完整分母、安全和计分。另可用 `python -m research.capture.generalization.record 3200003 2 --transfer "$two"` 录制同场景重跑。检查产物及 `FINISHED`、`COMPLETE` 或 `VERIFIED`，不要仅看 Kit 退出码。

本次第二组运输复核使用 `--base 3300000 --gain 3`，其余同第一次。两档通过。已交付的 `two`、`one` 分别是 `transfer/validation-adaptive-2ms-175643-442665.csv` 与 `transfer/validation-adaptive-1ms-175850-946635.csv`。前一组不可用作扩大训练的证据。

### C–D：承接研究和独立复核

沿用 [泛化方案](PLAN_generalization.md) 的全范围。先验证首触前 0.4–0.8 s 网口预整形，再测 0–80 ms 柔顺、80–500 ms 防滑和偏载、承托后载荷分配与制动。保留 Lee、原滑移反馈、纯控制和时序残差 MAPPO 消融。共享 actor 不访问质量、类别或未来轨迹，集中 critic 允许训练真值。风险预测仅使用硬停前有效前缀，禁止使用越限后状态。训练首轮预算依次为 0.5/1/2/4/1 M 新增控制转换，联合阶段 80% 联合、10% 名义、10% 低速。先单种子筛选，再复核两种子。

最终固定新场景，每种方法每档 192 例：单因素各 24、联合 60、名义 20、低速 16。2/1 ms 配对；联合各 ≥48/60、各形状 ≥14/20、名义 ≥18/20。保持 45 mm、0.12 m、原首触同一步永久释放及严格 >4.5 m/s；同段承托 ≥0.5 s、净运输 ≥1 m、连续恢复 ≥0.25 s，参考结束仍安全。失托清零。任何条件不齐只报告已完成项目，独立集不开启。录像限原生实时相机，从重置到预定结束，保留计分终止帧、实际结局及解码核验。剩余空间不足 30 GB 不新增大文件。

### 最小闭环与后续续训

仅用已经通过 2 ms 运输门槛的 JSON 启动预整形小试。单批训练用于验证恢复和采样逻辑，不是正式预算。使用新的 `root`，不要把重跑写入已交付的目录。每批单独启动 Isaac，重置全部环境；固定训练种子 13201，以迭代号派生各批随机流。训练编号 `4100000 + 1000 × iteration` 起，预整形用 3400000，四路开发用 3650000，最终测试用 3800000。原策略为上一轮泛化 `best.pt`，不是从头训练。

```bash
root=$(dirname "$out")
python -m research.capture.adaptive.preshape --output "$root/preshape" --transport "${two%.csv}.json"
runner=(python -m research.capture.adaptive.train)
settings=(--output "$root/recurrent" --height .5 --unload)
"${runner[@]}" train "${settings[@]}"
for ms in 2 1; do
  "${runner[@]}" dev "${settings[@]}" --ms "$ms" --resume "$root/recurrent/latest.pt" --compare
done
```

`--compare` 每种方法各 36 联合、9 名义、9 低速，依次为原泛化网络、加滑移、再加预整形与四角卸载、再加 GRU。各方法共享样本，槽位不同；同方法两档槽位相同。仅当前训练权重与开发记录相符时可用 `python -m research.capture.generalization.record SCENE 2 --adaptive DEV.csv --variant 3`。保留实际计分结局；遇深度硬停则作废，不强行续录。

`run_net_preshape.py` 另加 `--interventions --base 3450000 --count 30` 可在新开发集比较一至三倍卸载、三倍加平滑起飞、三倍降低垂向首触参考速度。`train_net_adaptive.py` 可用 `--gain` 替代 `--unload`（一倍），`--smooth-z` 开启起飞高度平滑。续训须与检查点的控制设置一致。首批和续训权重分目录保存，保证可复核原生录像。

开发诊断：将 `--compare` 替换为 `--amplitude`，在同一组合控制上比较零学习动作、仅原 actor、加 GRU、将 GRU 修正分别放大 8 与 32 倍。只放大均值修正，仍钳制在 ±0.15，不修改安全阈值。只允许 `dev`；不可与四路录像入口混用。首个预算检查点如无开发收益且名义、低速回退，先做该诊断，不自动扩大训练或选为最佳。

扩大训练之前，两个步长在相同独立运输场景上均须 ≥54/60。通过后设置 `evidence=(--transport "${two%.csv}.json" "${one%.csv}.json")`，用 `"${runner[@]}" train "${settings[@]}" "${evidence[@]}" --iteration 1 --resume "$root/recurrent/latest.pt"`，严格递增迭代号。每批只统计有效环境步，`latest.pt` 原子替换；仅在开发集证明改善后另存最佳。首轮没有完成多种子和开发筛选时不得使用 `test`。最终评估入口 `test` 与 `dev` 相同，但去掉 `--compare` 并传入 `"${evidence[@]}"`，每种方法单独启动：`--plain --zero` 零残差、`--plain --basic` 原基础权重、`--plain` 泛化权重、不加参数为滑移、`--height .5 --unload` 为组合控制，再加 `--resume` 为时序策略。纯控制消融使用 `--zero --height .5 --unload`。每种方法两档通过相同的汇总脚本复核。
