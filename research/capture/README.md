# 捕捉研究对照

按[公共说明](../README.md)初始化环境。下列入口只显示参数，不训练、不打开留出集。

```bash
python -m research.capture.cube.study --help
python -m research.capture.generalization.series --help
python -m research.capture.adaptive.train --help
```

- [cube](cube/)：名义方块 MAPPO。`continuation.py` 处理续训，`audit.py` 处理物理、升档及验收证据，`record.py` 实录。旧批次的过期 `freeze` 不用于新实验。
- [generalization](generalization/)：`series.py` 按阶段启动 `run.py` 子进程，场景采样见 [scenarios.py](../common/scenarios.py)，多形状环境见 [net_domain_env.py](../../omni_drones/envs/transport/net_domain_env.py)。原权重为 `quality_reports/26-12-22-net_capture_cube/basic-bounded/786432.pt`。
- [adaptive](adaptive/)：`stability.py`、`preshape.py` 和 `train.py` 分别研究稳定性、预整形和时序残差。`analyze.py` 汇总，录像通过 `generalization.record` 启动。

使用新输出目录，历史批次只读。复算旧物理审计时须指定 `--output` 指向新文件。研究条件见 [方块方案](../../PLAN.md) 与 [泛化方案](../../PLAN_generalization.md)。
