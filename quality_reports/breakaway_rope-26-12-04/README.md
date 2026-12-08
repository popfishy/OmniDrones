# 40 g 球的独立悬绳与承载台架

使用 Isaac Sim 4.1.0，物理步长 1/240 s。直径 0.26 m、质量 0.04 kg 的动态刚体球全程受到 9.81 m/s² 重力。固定悬点使用单向弹簧阻尼悬绳模型，原长 0.70 m，刚度 60 N/m，阻尼 1.5 N·s/m。每步在绳子拉紧时用伸长量和径向速度计算张力。当候选张力首次严格大于 0.45 N 时锁定断裂状态，该步起撤去悬绳力和台架施加的向下测试力。位姿、线速度和角速度在切换瞬间直接从物理视图读取，后续自由落体和碰撞由 PhysX 求解。这里的阈值是弹簧力代理的判据。

| 工况 | 重复次数 | 验证 |
| --- | ---: | --- |
| 阈值下保持 | 3 | 静态张力约 0.3924 N，峰值约 0.4407 N，悬挂保持 |
| 断绳后固定平板承载 | 3 | 候选张力约 0.45015 N 时断开，约 2.11 s 首次接触，约 2.21 s 达到持续承载，反力约 0.3924 N |
| 断绳后反弹 | 3 | 高恢复系数固定平板，接触后出现约 2.44 m/s 向上速度 |
| 断绳后滑落 | 3 | 球离开斜板，其后与斜板的反力降为零 |
| 下方托举 | 3 | 支承件抬升，悬绳张力降至 0 N，支承件接管球重，悬绳保持连接 |

每次试验前恢复球位姿、线速度、角速度和悬绳状态。台架测得断裂切换瞬间状态差为 0，接触前自由落体加速度约为 −9.810 m/s²。CSV 每步记录候选张力、实际悬绳力、额外测试力、切换前后状态和来自支承试件的接触反力。接触与持续承载分别由冲量换算反力和连续 24 步稳定支撑判定。

- [逐工况判据与数值](verification/summary.json) · [逐步数据](verification/samples.csv)
- [断绳和平板承载](verification/flat_support.mp4) · [反弹](verification/rebound.mp4) · [斜板滑落](verification/roll_off.mp4) · [阈值下保持](verification/holds_below.mp4) · [下方托举](verification/lift_from_below.mp4)

```bash
conda activate sim
python scripts/test/check_breakaway_rope.py quality_reports/breakaway_rope-26-12-04/verification --video
```
