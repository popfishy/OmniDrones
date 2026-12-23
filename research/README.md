# 科研实验入口

当前先验证[四机稳定运输](transport/README.md)，再研究高速首触。三机论文复现与早期捕捉是对照，不是运输入口的前置运行步骤。

| 要做什么 | 从哪里开始 |
|---|---|
| 四机运输、调参、录像、分析 | [transport](transport/README.md) |
| MARTS 三机吊运、作者 C++ 规划器 | [marts](marts/README.md) |
| 方块 MAPPO、域随机化、GRU | [capture](capture/README.md) |
| 环境初始化、场景采样、录像校验、统计 | [common](common/) |
| 单测和回归 | [tests](../tests/README.md) |

所有科研命令从仓库根目录运行。Isaac Sim 4.1 环境：

```bash
conda activate sim
export ISAACSIM_PATH="$HOME/.local/share/ov/pkg/isaac-sim-4.1.0"
source "$ISAACSIM_PATH/setup_conda_env.sh"
export DISPLAY= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python -m research.transport.run --help
```

新增实验放在对应课题下。可复用的控制器、轨迹、仿真环境分别放在 `omni_drones/controllers/`、`omni_drones/planning/`、`omni_drones/envs/`，不反向导入 `research`。通用训练保留在 `scripts/`。录像校验见 [common/recording.py](common/recording.py)。实验输出写到新的 `quality_reports/` 批次，不纳入 Git。

旧命令使用重构前版本 `d54f04f`；更早的过门、森林和悬球见 [归档索引](../quality_reports/README.md)。不要用当前源码替换旧实验的冻结记录。
