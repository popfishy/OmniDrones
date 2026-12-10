# 四机绳网在 4.55–4.60 m/s 下承接悬挂球的 MAPPO 对照

在 Isaac Sim 4.1.0 中使用四架 `DifferentialUAV`、五次样条和 Lee 跟踪控制。40 g 球的初始高度为 3.25 m，悬点高度为 6.50 m，断绳阈值为 0.45 N。球网接触模型和原完整通过判据沿用历史配置。高速完整通过要求首次有效接触施力前一个物理步的实测网心三维速度严格大于 4.5 m/s，并满足原来的断绳归因、承托、运输、恢复及物理约束。 [原仿真与步长对照](../26-12-09-net_suspended_ball_speed/README.md)

## 基线、参考轨迹和选模

复现 `vx415_pitch8`、`split45` 和 `runup_500`，原完整通过分别为 20/20、1/20 和 0/20，高速完整通过均为 0/20。`split45` 有 19 次断绳后掉球。`runup_500` 的 20 次物理断绳均未通过原归因判据，随后掉球。开发过程中先小幅提高接近段参考速度和调整减速，再将起点从 −9.0 m 向前置为 −10.8 m，终点调整为 10.8 m。室内边界、球和悬点位置沿用原配置。冻结轨迹 `vx435_long` 在 6 个开发起点以 4.569–4.577 m/s 完成 6/6。实测中间档的俯仰参考沿用 8°。 [基线记录](baseline/) · [开发轨迹与速度汇总](comparison.json) · [冻结参考](frozen-reference.json)

两个 MAPPO 组均使用相同网络、初始随机种子 30102、64 个并行环境和 196,608 环境帧训练预算。对两个组都在种子 103100–103105 的开发起点上按高速完整通过数、原完整通过数和目标速度区间内的完整通过数依次选模，同分优先选早期检查点。原奖励和分阶段奖励分别选中 49,152 帧、4,096 帧的检查点。分阶段奖励组在 196,608 帧时开发集为 3/6，通过率随训练非单调。训练采用名义步长，每组使用一个训练随机种子。 [原奖励选模与检查点路径](selection/legacy/selection.json) · [分阶段奖励选模与检查点路径](selection/staged/selection.json) · [训练曲线](training.png)

## 奖励及约束

接近窗口以参考中点时间为中心，半宽 1.6 s。位置、水平速度、竖直速度和绳端惩罚权重分别为 0.8、0.9、1.1、2.0。首次接触的速度奖励随接触前速度从 4.35 到 4.60 m/s 线性增加，上限为 2，触发一次。确认断绳归因后，最长连续承托时间的新增部分最多得 5 分，且在累计到 1 s 后封顶。相对速度惩罚权重为 1.0。有效运输的新增距离奖励最高 3 分，首次恢复最高 3 分。原终局成功的 12 分由高速完整通过的 25 分替代。所有按时间累计的项均以秒为单位，接触和恢复等事件按次数计，承托和运输也分别按已奖励的最高连续时长和距离记账。重复失去承托再进入网内不会重复获得已计分部分。 [训练实际配置](training/staged/hydra/.hydra/config.yaml)

在代表回合的分阶段奖励复核中，低速完整通过的总回报为 56.98，两个掉球对照为 26.82 和 27.61，高速完整通过为 88.37。通过回合在 15 s 后有效承托的 74 个采样点上，承托和运输奖励增量均为零，终局奖励在最后一步触发。部分环境重置已在 3 个并行场景中核验，目标环境的接触、承托和奖励状态归零，相邻场景状态保留。用 8 ms 回合核对了承托累计及终局奖励。实测速度接近时，`vx415_pitch8` 和 `split45` 的全网拟合倾角分别为 15.91–16.39° 和约 19.42–19.83°，但 `split45` 的通过样本和失败样本的拟合与局部倾角范围重叠。首轮保留倾角诊断量，奖励未加固定倾角目标，动作残差沿用原比例。 [奖励对照](controls/) · [并行重置记录](validation/partial-reset/summary.json)

## 留出结果

三个控制组使用同一参考、同一物理配置及相同的 20 个新起始扰动，种子为 104200–104219。物理步长为 1/62 s。

| 控制组 | 首次有效接触前实测速度 | 速度达标 | 归因断绳 | 持续承托 | 完整通过 | 高速完整通过 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lee 零残差 | 4.564–4.583 m/s | 20/20 | 19/20 | 20/20 | 17/20 | 17/20 |
| 原奖励 MAPPO | 4.566–4.583 m/s | 20/20 | 19/20 | 20/20 | 19/20 | 19/20 |
| 分阶段奖励 MAPPO | 4.565–4.583 m/s | 20/20 | 20/20 | 20/20 | 19/20 | 19/20 |

分阶段奖励组达到首轮可靠档门槛。本批样本中两种 MAPPO 奖励的完整通过数相同。原奖励组失败于断绳归因，分阶段奖励组唯一失败为终点恢复超时。零残差组有一次归因失败、两次通过了阶段恢复确认但未满足终止时条件。三组的留出回合均未触发残差动作饱和。分阶段奖励组竖直速度为 1.836–1.848 m/s，拟合网面倾角为 17.52–18.11°。 [逐回合 CSV](holdout/) · [事件表](events.csv) · [速度和姿态分布](boundary.png)

## 步长复核及回放

| 条件 | 种子 | 约 16.13 ms 接触前速度与结果 | 8 ms 接触前速度与结果 | 接触至断绳时延 |
| --- | ---: | --- | --- | --- |
| 分阶段奖励 MAPPO，最快通过 | 104214 | 4.583 m/s，通过 | 4.564 m/s，承托后掉球 | 0.323 → 0.408 s |
| 原奖励 MAPPO，最快通过 | 104214 | 4.583 m/s，通过 | 4.562 m/s，通过 | 0.323 → 0.408 s |
| 分阶段奖励 MAPPO，留出失败起点 | 104209 | 并行留出 4.565 m/s、恢复超时；单环境录像复跑通过 | 4.561 m/s，通过 | 单环境 0.323 → 0.408 s |

进一步用同一批 20 个起点、同样的 20 环境并行方式和冻结策略在 8 ms 下复测。三个组均有 20/20 达到速度、断绳归因和连续承托判据，但后续部分回合掉球。

| 控制组 | 8 ms 接触前速度 | 高速完整通过 | 承托后掉球 |
| --- | ---: | ---: | ---: |
| Lee 零残差 | 4.550–4.574 m/s | 17/20 | 3/20 |
| 原奖励 MAPPO | 4.554–4.575 m/s | 13/20 | 7/20 |
| 分阶段奖励 MAPPO | 4.555–4.578 m/s | 13/20 | 7/20 |

两组 MAPPO 在 8 ms 下均未达到 18/20。种子 104209 在单环境复跑中未复现名义步长并行超时，报告保留两条结果。峰值压入深度分别随回合记录，例如分阶段奖励种子 104214 为约 0.108 m 和 0.105 m。两种步长的视频均为原生 1920×1080、1 倍速、左下角小轨迹图，桨叶由转速驱动。 [8 ms 完整配对数据](holdout-fine/) · [分阶段奖励通过视频](video/staged-pass/vx435_long/episode.mp4) · [同起点 8 ms 掉球视频](video/staged-8ms-fall/vx435_long/episode.mp4) · [原奖励通过视频](video/legacy-pass/vx435_long/episode.mp4) · [速度、网面、绳端与接触力时序](video/staged-pass/vx435_long/events.png) · [终止帧和解码核验](video-verification.json)

## 复现

在已配置 Isaac Sim 4.1.0 的 `sim` Bash 环境中，从仓库根目录运行。冻结策略路径和逐次评估命令见 `selection.json` 与各回合的 `command.json`。

```bash
src=quality_reports/26-12-09-net_suspended_ball_mappo_speed
out=outputs/suspended-ball-mappo-speed-repro
for step in baseline development train select holdout holdout-fine reset reward-controls; do
  bash "$src/command.sh" "$step" "$out"
done
bash "$src/command.sh" replay "$out" staged 104214 staged-pass
bash "$src/command.sh" replay "$out" staged 104209 staged-fail
bash "$src/command.sh" replay "$out" legacy 104214 legacy-pass
bash "$src/command.sh" replay-fine "$out" staged 104214 staged-8ms-fall
python scripts/report_suspended_ball_mappo_speed.py "$out"
python scripts/verify_net_speed_video.py "$out/video-verification.json" \
  "$out/video/staged-pass/vx435_long" "$out/video/staged-8ms-fall/vx435_long" \
  "$out/video/legacy-pass/vx435_long" "$out/video/staged-fail/vx435_long"
```
