# MARTS 三机吊运复现

按[公共说明](../README.md)初始化环境。`build.py` 在 `~/.cache/marts/` 构建作者 C++ 规划导出器，`planner.py` 调用它，`simulation.py` 执行三机仿真。控制器见 [indi.py](../../omni_drones/controllers/indi.py)。这不是四机柔性网规划器。

```bash
python -m research.marts.reproduce --stage planner
python -m research.marts.reproduce --stage smoke
python -m research.marts.reproduce --stage all
```

`planner` 只测规划；后两者启动 Isaac Sim。使用 `all` 打印的实际输出目录录制：`python -m research.marts.record "$run" --case uncertainty_140 --mode P2`。点云与异步改目标由 `system.py` 单独运行，需要 ROS 仓库中的地图文件，见 [PLAN_MARTS.md](../../PLAN_MARTS.md)。[历史复现结果](../../quality_reports/26-12-22-marts_reproduction/README.md)。
