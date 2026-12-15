# 留出评估结果

每种条件使用相同的 60 个留出组合。

| 步长或状态条件 | 控制组 | 低球 | 中球 | 高球 | 参考生成 | 端到端通过 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| nominal | zero | 20/20 | 20/20 | 20/20 | 60/60 | 60/60 |
| nominal | legacy | 20/20 | 20/20 | 20/20 | 60/60 | 60/60 |
| nominal | staged | 20/20 | 20/20 | 20/20 | 60/60 | 60/60 |
| fine | zero | 17/20 | 19/20 | 20/20 | 60/60 | 56/60 |
| fine | legacy | 18/20 | 19/20 | 20/20 | 60/60 | 57/60 |
| fine | staged | 20/20 | 18/20 | 20/20 | 60/60 | 58/60 |
| noise-positive | zero | 20/20 | 20/20 | 20/20 | 60/60 | 60/60 |
| noise-positive | legacy | 20/20 | 20/20 | 20/20 | 60/60 | 60/60 |
| noise-positive | staged | 20/20 | 20/20 | 20/20 | 60/60 | 60/60 |
| noise-negative | zero | 20/20 | 20/20 | 20/20 | 60/60 | 60/60 |
| noise-negative | legacy | 20/20 | 20/20 | 20/20 | 60/60 | 60/60 |
| noise-negative | staged | 20/20 | 20/20 | 20/20 | 60/60 | 60/60 |

[各档飞行通过率与首个失败原因](comparison.json) · [冻结策略与选模](selection/)

## 代表回放

- 球高 3.33 m，种子 731129，ball_floor。 [回放](video/fine-medium-fail/episode.mp4) · [事件曲线](video/fine-medium-fail/events.png)
- 球高 3.51 m，种子 731140，通过。 [回放](video/high-pass/episode.mp4) · [事件曲线](video/high-pass/events.png)
- 球高 3.11 m，种子 731100，通过。 [回放](video/low-pass/episode.mp4) · [事件曲线](video/low-pass/events.png)
- 球高 3.31 m，种子 731120，通过。 [回放](video/medium-pass/episode.mp4) · [事件曲线](video/medium-pass/events.png)

[视频帧与解码核验](video-verification.json)
